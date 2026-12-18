# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2025 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""JAX implementation of UKAEA's TGLFNN model."""

from collections.abc import Callable, Mapping
import functools
from typing import Any, Literal

from fusion_surrogates.common import networks
from fusion_surrogates.common import transforms
import jax
import jax.numpy as jnp
import numpy as np
import tglfnn_ukaea as tglfnn_ukaea_lib


def _eval_with_pointwise_jvp(
    pointwise_fn: Callable[[jax.Array], jax.Array],
    inputs: jax.Array,
) -> jax.Array:
  """Evaluates a pointwise `[mean, variance]` flux with an exact `custom_jvp`.

  Each flux is independent across leading batch dimensions, so computing the
  local `(2, n_inputs)` Jacobian once on the unbatched primal via reverse-mode
  AD avoids propagating `O(n_state)` tangent columns through the network
  during dense `jax.jacfwd` (e.g. TORAX Newton-Raphson). This rule is tuned
  for dense `jacfwd`; a single-tangent `jvp` runs 1 forward and 2 backward
  passes per point.

  Args:
    pointwise_fn: Function mapping `(..., n_inputs)` to `(..., 2)`
      independently per leading batch element, without closing over traced
      JAX values.
    inputs: Input array of shape `(..., n_inputs)`.

  Returns:
    Array of shape `(..., 2)` matching `pointwise_fn(inputs)`.
  """

  @jax.custom_jvp
  def _eval(x: jax.Array) -> jax.Array:
    return pointwise_fn(x)

  @_eval.defjvp
  def _eval_jvp(
      primals: tuple[jax.Array, ...], tangents: tuple[jax.Array, ...]
  ) -> tuple[jax.Array, jax.Array]:
    (x,) = primals
    (dx,) = tangents
    x_2d = x.reshape(-1, x.shape[-1])

    def _point_val_and_grads(
        x_pt: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      y_pt, vjp_fn = jax.vjp(pointwise_fn, x_pt)
      # Keep separate mean/variance VJP pulls so XLA can dead-code-eliminate
      # the variance backward pass when only flux means are differentiated
      # (e.g. in TORAX).
      dmu_dx = vjp_fn(jnp.array([1.0, 0.0], dtype=y_pt.dtype))[0]
      dvar_dx = vjp_fn(jnp.array([0.0, 1.0], dtype=y_pt.dtype))[0]
      return y_pt, dmu_dx, dvar_dx

    y_2d, dmu_2d, dvar_2d = jax.vmap(_point_val_and_grads)(x_2d)
    y = y_2d.reshape(x.shape[:-1] + (2,))
    dmu = jnp.sum(dmu_2d.reshape(x.shape) * dx, axis=-1)
    dvar = jnp.sum(dvar_2d.reshape(x.shape) * dx, axis=-1)
    return y, jnp.stack([dmu, dvar], axis=-1).astype(y.dtype)

  return _eval(inputs)


class TGLFNNukaeaModel:
  """UKAEA TGLF surrogate.

  This implementation is based on the original ONNX models.
  This object is intended for use as static argument to jitted JAX
  functions. It therefore is immutable and hashes by value,
  not id.
  """

  def __init__(
      self,
      machine: Literal["step", "multimachine"] = "multimachine",
      version: str | None = None,
  ):
    """Loads the network.

    Args:
      machine: The machine the network was trained for.
      version: The version of the network to load. If None, uses
        `tglfnn_ukaea.DEFAULT_VERSIONS[machine]`.
    """
    self._machine: Literal["step", "multimachine"] = machine
    model_dict = tglfnn_ukaea_lib.load(machine, version=version)
    self._version: str = model_dict["version"].item()
    self._input_labels: tuple[str, ...] = tuple(
        model_dict["input_labels"].tolist()
    )
    self._output_labels: tuple[str, ...] = tuple(
        model_dict["output_labels"].tolist()
    )
    self._variance_epsilon: jax.Array = jnp.asarray(
        model_dict["variance_epsilon"], dtype=jnp.float32
    )

    # The outputs and ensemble members are applied by vmapping a single
    # GaussianMLP over stacked parameters, so all outputs must share the same
    # architecture.
    for key in ("num_estimators", "num_layers", "hidden_size"):
      if len(np.unique(model_dict[key])) != 1:
        raise ValueError(
            f"{key} differs between outputs ({model_dict[key]}), which is not"
            " supported"
        )
    self._n_ensemble: int = model_dict["num_estimators"][0].item()
    self._network = networks.GaussianMLP(
        num_hiddens=model_dict["num_layers"][0].item(),
        hidden_size=model_dict["hidden_size"][0].item(),
        dropout=0.0,  # Only used for training
        activation=model_dict["activation"].item(),
    )

    # Construct a PyTree of parameters
    # - Weights are stored per layer as (n_ensemble, out, in), i.e. transposed
    #   compared to the flax kernel
    # - "{output}/layer_{j}/{weight,bias}" -> "Dense_{j}/{kernel,bias}"
    # - Stacked for vmapping, with leading axes (n_outputs, n_ensemble)
    # - Stack on CPU in numpy, then convert to JAX arrays in float32.
    self._params = {
        f"Dense_{j}": {
            "kernel": jnp.asarray(
                np.stack([
                    model_dict[f"{label}/layer_{j}/weight"]
                    for label in self.output_labels
                ]).swapaxes(-1, -2),
                dtype=jnp.float32,
            ),
            "bias": jnp.asarray(
                np.stack([
                    model_dict[f"{label}/layer_{j}/bias"]
                    for label in self.output_labels
                ]),
                dtype=jnp.float32,
            ),
        }
        for j in range(self._network.num_hiddens)
    }

    # The input stats are (n_outputs, n_inputs) and the output stats
    # (n_outputs,), stored in float64 to match the ONNX models.
    self._input_means = jnp.asarray(model_dict["input_mean"], dtype=jnp.float64)
    self._input_stds = jnp.asarray(model_dict["input_std"], dtype=jnp.float64)
    self._output_means = jnp.asarray(
        model_dict["output_mean"], dtype=jnp.float64
    )
    self._output_stds = jnp.asarray(model_dict["output_std"], dtype=jnp.float64)

    # __init__ method is done, activate immutability
    self._frozen = True

  @property
  def machine(self) -> Literal["step", "multimachine"]:
    """The machine the network was trained for."""
    return self._machine

  @property
  def version(self) -> str:
    """TGLFNN-UKAEA model version number."""
    return self._version

  @property
  def input_labels(self) -> tuple[str, ...]:
    """Ordered tuple of input feature names."""
    return self._input_labels

  @property
  def output_labels(self) -> tuple[str, ...]:
    """Ordered tuple of output flux names."""
    return self._output_labels

  @property
  def variance_epsilon(self) -> jax.Array:
    """Per-output epsilon added to each ensemble member's predicted variance."""
    return self._variance_epsilon

  @property
  def n_ensemble(self) -> int:
    """Number of ensemble members per output."""
    return self._n_ensemble

  def predict(self, inputs: jax.Array) -> Mapping[str, jax.Array]:
    """Predicts the unnormalised mean and variance of each output flux.

    Args:
      inputs: Unnormalised input features of shape `(..., n_inputs)`, ordered
        as `self.input_labels`, where `n_inputs == len(self.input_labels)`.

    Returns:
      A mapping from each flux label in `self.output_labels` to a `float64`
      array of shape `(..., 2)` containing `[mean, variance]` along the
      trailing axis.
    """
    # Use a pointwise custom_jvp per flux so dense jacfwd avoids O(n_state)
    # tangent propagation through the network.
    return {
        label: _eval_with_pointwise_jvp(
            functools.partial(self._predict_single_output, flux_idx=i),
            inputs,
        )
        for i, label in enumerate(self.output_labels)
    }

  def _predict_single_output(
      self,
      inputs: jax.Array,
      flux_idx: int,
  ) -> jax.Array:
    """Predicts unnormalised [mean, variance] for a single output flux."""
    params = jax.tree_util.tree_map(lambda a: a[flux_idx], self._params)

    # Like the ONNX models, input and output normalisations run in float64
    # around the float32 network.
    normalized_inputs = transforms.normalize(
        inputs,
        mean=self._input_means[flux_idx],
        stddev=self._input_stds[flux_idx],
    ).astype(jnp.float32)

    # Vmap over the ensemble axis of this output's parameters, giving
    # predictions of shape (n_ensemble, ..., 2).
    member_predictions = jax.vmap(
        lambda p: self._network.apply(
            {"params": p}, normalized_inputs, deterministic=True
        )
    )(params)
    assert isinstance(member_predictions, jax.Array)

    # Combine the ensemble members
    member_means = member_predictions[..., 0]
    mean = jnp.mean(member_means, axis=0)
    # Aleatoric uncertainty = mean of the predicted variances (plus epsilon)
    aleatoric = (
        jnp.mean(member_predictions[..., 1], axis=0)
        + self._variance_epsilon[flux_idx]
    )
    # Epistemic uncertainty = variance of the predicted means
    epistemic = jnp.mean(jnp.square(member_means - mean), axis=0)

    output_mean = self._output_means[flux_idx]
    output_std = self._output_stds[flux_idx]
    mean = transforms.unnormalize(mean, mean=output_mean, stddev=output_std)
    variance = transforms.unnormalize(
        aleatoric + epistemic,
        mean=jnp.zeros_like(output_mean),
        stddev=output_std**2,
    )
    return jnp.stack([mean, variance], axis=-1)

  def __hash__(self) -> int:
    return hash((self.machine, self.version))

  def __eq__(self, other: Any) -> bool:
    return (
        isinstance(other, TGLFNNukaeaModel)
        and self.machine == other.machine
        and self.version == other.version
    )

  def __setattr__(self, attr, value):
    # pylint: disable=g-doc-args
    # pylint: disable=g-doc-return-or-yield
    """Override __setattr__ to make the class (sort of) immutable.

    Note that you can still do obj.field.subfield = x, so it is not true
    immutability, but this to helps to avoid some careless errors.
    """
    if getattr(self, "_frozen", False):
      raise AttributeError("TGLFNNukaeaModel is immutable.")
    return super().__setattr__(attr, value)
