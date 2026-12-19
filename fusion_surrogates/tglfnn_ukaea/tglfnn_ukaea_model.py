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
import dataclasses
import functools
import math
import pathlib
from typing import Any, Literal

from fusion_surrogates.common import networks
from fusion_surrogates.common import transforms
import jax
import jax.numpy as jnp
import numpy as np
import tglfnn_ukaea as tglfnn_ukaea_lib

_INT_CAL_FIELDS = frozenset({"rmin_idx", "betae_idx"})
_RESNET_V42_TOP_KEYS = (
    "num_estimators",
    "num_blocks",
    "hidden_size",
    "activation",
    "layer_norm_epsilon",
    "input_mean",
    "input_std",
    "input_log10_mask",
    "input_log10_floor",
    "output_mean",
    "output_std",
    "asinh_scale",
    "asinh_clip",
    "clamp_mean_min",
)
_RESNET_V42_FIXED_LAYERS = (
    "inp",
    "norm",
    "mean_head_0",
    "mean_head_2",
    "var_head_0",
    "var_head_2",
)
_RESNET_V42_BLOCK_LAYERS = ("norm", "linear1", "linear2")


def _validate_resnet_v42_keys(
    model_dict: Mapping[str, np.ndarray],
    output_labels: tuple[str, ...],
) -> None:
  """Raises `ValueError` if any required `resnet_v42` archive key is missing."""
  required_keys = list(_RESNET_V42_TOP_KEYS)
  cal_fields = dataclasses.fields(_ResNetV42Calibration)
  for i, label in enumerate(output_labels):
    for layer in _RESNET_V42_FIXED_LAYERS:
      required_keys.append(f"{label}/{layer}/weight")
      required_keys.append(f"{label}/{layer}/bias")
    for field in cal_fields:
      required_keys.append(f"{label}/cal/{field.name}")
    if "num_blocks" in model_dict:
      num_blocks = int(model_dict["num_blocks"][i].item())
      for b in range(num_blocks):
        for layer in _RESNET_V42_BLOCK_LAYERS:
          required_keys.append(f"{label}/block_{b}/{layer}/weight")
          required_keys.append(f"{label}/block_{b}/{layer}/bias")
  missing_keys = sorted(k for k in required_keys if k not in model_dict)
  if missing_keys:
    raise ValueError(
        f"Missing required resnet_v42 archive keys: {missing_keys}"
    )


def _ramp(
    x: jax.Array,
    ramp: jax.Array,
    *,
    descending: bool = False,
) -> jax.Array:
  """Piecewise-linear ramp clipped to [0, 1] from `(origin, width)`."""
  delta = ramp[0] - x if descending else x - ramp[0]
  return jnp.clip(delta / ramp[1], 0.0, 1.0)


@dataclasses.dataclass(frozen=True, eq=False)
class _ResNetV42Calibration:
  """Post-hoc physical variance calibration parameters for one flux."""

  theta: jax.Array
  aux_mean: jax.Array
  aux_std: jax.Array
  rmin_idx: int
  betae_idx: int
  var_floor: jax.Array
  z_clip: jax.Array
  aux_mean_floor: jax.Array
  aux_clip: jax.Array
  mag_scale: jax.Array
  mag_knots: jax.Array
  near_zero_scale: jax.Array
  neg_scale: jax.Array
  neg_clip: jax.Array
  betae_floor: jax.Array
  oc70_ramp: jax.Array
  oc85_ramp: jax.Array
  lowb_oc_rmin_ramp: jax.Array
  lowb_oc_betae_ramp: jax.Array
  eta_clip: jax.Array
  var_clip: jax.Array


@dataclasses.dataclass(frozen=True, eq=False)
class _ResNetV42Flux:
  """Network, parameters, and scaling state for one `resnet_v42` output flux."""

  label: str
  network: networks.GaussianResNet
  params: Mapping[str, Mapping[str, jax.Array]]
  input_mean: jax.Array
  input_std: jax.Array
  input_log10_mask: jax.Array
  input_log10_floor: jax.Array
  output_mean: jax.Array
  output_std: jax.Array
  asinh_scale: jax.Array
  asinh_clip: jax.Array
  clamp_mean_min: float | None
  calibration: _ResNetV42Calibration


def _calibrate_resnet_v42_variance(
    x32: jax.Array,
    z_in: jax.Array,
    mu: jax.Array,
    var: jax.Array,
    cal: _ResNetV42Calibration,
) -> jax.Array:
  """Applies the post-hoc log-linear physical variance calibration."""
  v0 = jnp.maximum(var, cal.var_floor)
  z_c = jnp.clip(z_in, cal.z_clip[0], cal.z_clip[1])

  aux_raw = jnp.stack(
      [
          jnp.log(jnp.maximum(jnp.abs(mu), cal.aux_mean_floor)),
          jnp.log(v0),
      ],
      axis=-1,
  )
  aux = jnp.clip(
      (aux_raw - cal.aux_mean) / cal.aux_std,
      cal.aux_clip[0],
      cal.aux_clip[1],
  )

  knots = cal.mag_knots
  q = jnp.log1p(jnp.abs(mu) / cal.mag_scale)
  r = jnp.clip((q[..., None] - knots[:-1]) / jnp.diff(knots), 0.0, 1.0)
  b_mag = jnp.concatenate(
      [1.0 - r[..., :1], r[..., :-1] - r[..., 1:], r[..., -1:]],
      axis=-1,
  )

  near_zero = jnp.exp(-jnp.abs(mu) / cal.near_zero_scale)[..., None]
  neg_in = jnp.clip(-mu / cal.neg_scale, cal.neg_clip[0], cal.neg_clip[1])
  neg = jax.nn.sigmoid(neg_in)
  neg_feat = jnp.stack([neg, neg * q], axis=-1)

  rmin = x32[..., cal.rmin_idx]
  log10_betae = jnp.log10(jnp.maximum(x32[..., cal.betae_idx], cal.betae_floor))
  oc70 = _ramp(rmin, cal.oc70_ramp)
  oc85 = _ramp(rmin, cal.oc85_ramp)
  lowb_oc = _ramp(rmin, cal.lowb_oc_rmin_ramp) * _ramp(
      log10_betae, cal.lowb_oc_betae_ramp, descending=True
  )
  oc_feats = jnp.stack([oc70, oc85, lowb_oc], axis=-1)

  ones = jnp.ones(mu.shape + (1,), dtype=jnp.float32)
  feats = jnp.concatenate(
      [ones, z_c, aux, b_mag, near_zero, neg_feat, oc_feats],
      axis=-1,
  )
  eta = jnp.clip(
      jnp.sum(feats * cal.theta, axis=-1),
      cal.eta_clip[0],
      cal.eta_clip[1],
  )
  return jnp.clip(v0 * jnp.exp(eta), cal.var_clip[0], cal.var_clip[1])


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
      model_path: str | pathlib.Path | None = None,
  ):
    """Loads the network.

    Args:
      machine: The machine the network was trained for. When `model_path` is
        provided, acts purely as a label (still stored and included in
        `__hash__`/`__eq__`).
      version: The version of the network to load from the `tglfnn_ukaea`
        package. If None and `model_path` is None, uses
        `tglfnn_ukaea.DEFAULT_VERSIONS[machine]`. Mutually exclusive with
        `model_path`.
      model_path: Optional path to a local `.npz` parameter archive (including
        `resnet_v42` models). Resolved to a canonical path string that is hashed
        by `__hash__`/`__eq__` for JAX JIT caching (so editing a file in place
        at the same path will not invalidate cached compilations).
    """
    if version is not None and model_path is not None:
      raise ValueError("Cannot specify both 'version' and 'model_path'.")

    self._machine: Literal["step", "multimachine"] = machine
    if model_path is not None:
      resolved_path = pathlib.Path(model_path).resolve()
      with np.load(resolved_path, allow_pickle=False) as data:
        model_dict = {key: data[key] for key in data.files}
      self._model_path: str | None = str(resolved_path)
    else:
      model_dict = tglfnn_ukaea_lib.load(machine, version=version)
      self._model_path = None

    self._version: str = str(model_dict["version"].item())
    self._architecture: str = (
        str(model_dict["architecture"].item())
        if "architecture" in model_dict
        else "mlp"
    )
    self._input_labels: tuple[str, ...] = tuple(
        model_dict["input_labels"].tolist()
    )
    self._output_labels: tuple[str, ...] = tuple(
        model_dict["output_labels"].tolist()
    )
    self._variance_epsilon: jax.Array = jnp.asarray(
        model_dict["variance_epsilon"], dtype=jnp.float32
    )

    if self._architecture == "mlp":
      self._init_mlp(model_dict)
    elif self._architecture == "resnet_v42":
      self._init_resnet_v42(model_dict)
    else:
      raise ValueError(
          f"Unsupported TGLFNN-UKAEA architecture: {self._architecture!r}"
      )

    # __init__ method is done, activate immutability
    self._frozen = True

  def _init_mlp(self, model_dict: Mapping[str, np.ndarray]) -> None:
    """Initializes legacy ParallelDeepEnsemble GaussianMLP parameters."""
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

  def _init_resnet_v42(self, model_dict: Mapping[str, np.ndarray]) -> None:
    """Initializes STEP EM 5.0.x `resnet_v42` per-flux ensembles."""
    _validate_resnet_v42_keys(model_dict, self.output_labels)

    if len(np.unique(model_dict["num_estimators"])) != 1:
      raise ValueError(
          "num_estimators differs between outputs"
          f" ({model_dict['num_estimators']}); a uniform ensemble size across"
          " outputs is required by the scalar n_ensemble property."
      )
    self._n_ensemble = int(model_dict["num_estimators"][0].item())

    def _dense_params(prefix: str) -> dict[str, jax.Array]:
      return {
          "kernel": jnp.asarray(
              model_dict[f"{prefix}/weight"].swapaxes(-1, -2),
              dtype=jnp.float32,
          ),
          "bias": jnp.asarray(model_dict[f"{prefix}/bias"], dtype=jnp.float32),
      }

    def _norm_params(prefix: str) -> dict[str, jax.Array]:
      return {
          "scale": jnp.asarray(
              model_dict[f"{prefix}/weight"], dtype=jnp.float32
          ),
          "bias": jnp.asarray(model_dict[f"{prefix}/bias"], dtype=jnp.float32),
      }

    fluxes = []
    for i, label in enumerate(self.output_labels):
      num_blocks = int(model_dict["num_blocks"][i].item())
      hidden_size = int(model_dict["hidden_size"][i].item())
      mean_head_hidden = int(model_dict[f"{label}/mean_head_0/weight"].shape[1])
      var_head_hidden = int(model_dict[f"{label}/var_head_0/weight"].shape[1])
      activation = str(model_dict["activation"][i])
      ln_eps = float(model_dict["layer_norm_epsilon"][i].item())

      network = networks.GaussianResNet(
          num_blocks=num_blocks,
          hidden_size=hidden_size,
          mean_head_hidden_size=mean_head_hidden,
          var_head_hidden_size=var_head_hidden,
          activation=activation,
          layer_norm_epsilon=ln_eps,
      )

      params: dict[str, dict[str, jax.Array]] = {
          "inp": _dense_params(f"{label}/inp"),
          "norm": _norm_params(f"{label}/norm"),
          "mean_head_0": _dense_params(f"{label}/mean_head_0"),
          "mean_head_2": _dense_params(f"{label}/mean_head_2"),
          "var_head_0": _dense_params(f"{label}/var_head_0"),
          "var_head_2": _dense_params(f"{label}/var_head_2"),
      }
      for b in range(num_blocks):
        params[f"block_{b}_norm"] = _norm_params(f"{label}/block_{b}/norm")
        params[f"block_{b}_linear1"] = _dense_params(
            f"{label}/block_{b}/linear1"
        )
        params[f"block_{b}_linear2"] = _dense_params(
            f"{label}/block_{b}/linear2"
        )

      cal_prefix = f"{label}/cal"
      cal_kwargs = {}
      for field in dataclasses.fields(_ResNetV42Calibration):
        raw = model_dict[f"{cal_prefix}/{field.name}"]
        if field.name in _INT_CAL_FIELDS:
          cal_kwargs[field.name] = int(raw.item())
        else:
          cal_kwargs[field.name] = jnp.asarray(raw, dtype=jnp.float32)
      calibration = _ResNetV42Calibration(**cal_kwargs)

      clamp_val = float(model_dict["clamp_mean_min"][i].item())
      fluxes.append(
          _ResNetV42Flux(
              label=label,
              network=network,
              params=params,
              input_mean=jnp.asarray(
                  model_dict["input_mean"][i], dtype=jnp.float32
              ),
              input_std=jnp.asarray(
                  model_dict["input_std"][i], dtype=jnp.float32
              ),
              input_log10_mask=jnp.asarray(
                  model_dict["input_log10_mask"][i], dtype=jnp.bool_
              ),
              input_log10_floor=jnp.asarray(
                  model_dict["input_log10_floor"][i], dtype=jnp.float32
              ),
              output_mean=jnp.asarray(
                  model_dict["output_mean"][i], dtype=jnp.float32
              ),
              output_std=jnp.asarray(
                  model_dict["output_std"][i], dtype=jnp.float32
              ),
              asinh_scale=jnp.asarray(
                  model_dict["asinh_scale"][i], dtype=jnp.float32
              ),
              asinh_clip=jnp.asarray(
                  model_dict["asinh_clip"][i], dtype=jnp.float32
              ),
              clamp_mean_min=clamp_val if math.isfinite(clamp_val) else None,
              calibration=calibration,
          )
      )

    self._resnet_fluxes = tuple(fluxes)

  @property
  def machine(self) -> Literal["step", "multimachine"]:
    """The machine the network was trained for."""
    return self._machine

  @property
  def version(self) -> str:
    """TGLFNN-UKAEA model version number."""
    return self._version

  @property
  def model_path(self) -> str | None:
    """Resolved path to custom `.npz` weights, if loaded from disk."""
    return self._model_path

  @property
  def architecture(self) -> str:
    """Underlying network architecture identifier (`mlp` or `resnet_v42`)."""
    return self._architecture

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
      array (or `float32` if `jax_enable_x64` is disabled) of shape `(..., 2)`
      containing `[mean, variance]` along the trailing axis.
    """
    if self._architecture == "resnet_v42":
      return self._predict_resnet_v42(inputs)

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
    # Force full float32 matmul precision so GPUs do not fall back to 10-bit
    # TF32, which breaks CPU/GPU parity and stalls Newton-Raphson solves.
    with jax.default_matmul_precision("highest"):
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

  def _predict_resnet_v42(self, inputs: jax.Array) -> Mapping[str, jax.Array]:
    """Predicts [mean, calibrated_variance] for all `resnet_v42` fluxes."""
    out_dtype = jax.dtypes.canonicalize_dtype(jnp.float64)
    x32 = jnp.asarray(inputs, dtype=jnp.float32)
    return {
        flux.label: (
            _eval_with_pointwise_jvp(
                functools.partial(self._predict_resnet_v42_flux, flux_idx=i),
                x32,
            ).astype(out_dtype)
        )
        for i, flux in enumerate(self._resnet_fluxes)
    }

  def _predict_resnet_v42_flux(
      self, x32: jax.Array, flux_idx: int
  ) -> jax.Array:
    """Predicts float32 [mean, calibrated_variance] for one flux."""
    flux = self._resnet_fluxes[flux_idx]
    # Run end-to-end in float32 with highest matmul precision to match the
    # 5.0.x ONNX graphs and avoid FP64 upcasts under jax_enable_x64=True.
    with jax.enable_x64(False), jax.default_matmul_precision("highest"):
      log_x = jnp.log10(jnp.maximum(x32, flux.input_log10_floor))
      xt = jnp.where(flux.input_log10_mask, log_x, x32)
      z_in = (xt - flux.input_mean) / flux.input_std

      # Vmap over the ensemble axis of this output's parameters, giving
      # predictions of shape (n_ensemble, ..., 2).
      member_predictions = jax.vmap(
          lambda p: flux.network.apply({"params": p}, z_in)
      )(flux.params)
      assert isinstance(member_predictions, jax.Array)

      mu_raw = member_predictions[..., 0]
      v_raw_head = member_predictions[..., 1] + self._variance_epsilon[flux_idx]

      # Inverse asinh target scaling per ensemble member before aggregation.
      z_y = mu_raw * flux.output_std + flux.output_mean
      v_y = v_raw_head * jnp.square(flux.output_std)
      zc = jnp.clip(z_y, flux.asinh_clip[0], flux.asinh_clip[1])
      sinh_z = jnp.sinh(zc)
      cosh_z = jnp.cosh(zc)
      m_phys = flux.asinh_scale * sinh_z
      v_phys = jnp.square(flux.asinh_scale) * v_y * jnp.square(cosh_z)

      mu = jnp.mean(m_phys, axis=0)
      var = jnp.mean(v_phys, axis=0) + jnp.mean(jnp.square(m_phys - mu), axis=0)
      if flux.clamp_mean_min is not None:
        mu = jnp.maximum(mu, jnp.float32(flux.clamp_mean_min))
      var = jnp.maximum(var, jnp.float32(0.0))

      v_cal = _calibrate_resnet_v42_variance(
          x32=x32,
          z_in=z_in,
          mu=mu,
          var=var,
          cal=flux.calibration,
      )
      return jnp.stack([mu, v_cal], axis=-1)

  def __hash__(self) -> int:
    return hash((self.machine, self.version, self.model_path))

  def __eq__(self, other: Any) -> bool:
    return (
        isinstance(other, TGLFNNukaeaModel)
        and self.machine == other.machine
        and self.version == other.version
        and self.model_path == other.model_path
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
