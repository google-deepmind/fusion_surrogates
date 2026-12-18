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

"""Tests for UKAEA's TGLFNN surrogate."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from fusion_surrogates.tglfnn_ukaea import tglfnn_ukaea_model
import jax
import jax.numpy as jnp
import numpy as np
import tglfnn_ukaea as tglfnn_ukaea_lib

jax.config.update("jax_enable_x64", True)


class TGLFNNukaeaModelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name="batched_inputs",
          input_shape=(5, 10, 13),
          expected_output_shape=(5, 10, 2),
      ),
      dict(
          testcase_name="non_batched_inputs",
          input_shape=(10, 13),
          expected_output_shape=(10, 2),
      ),
      dict(
          testcase_name="single_point_inputs",
          input_shape=(13,),
          expected_output_shape=(2,),
      ),
      dict(
          testcase_name="single_batch_dimension",
          input_shape=(1, 3, 13),
          expected_output_shape=(1, 3, 2),
      ),
      dict(
          testcase_name="single_data_dimension",
          input_shape=(3, 1, 13),
          expected_output_shape=(3, 1, 2),
      ),
  )
  def test_predict_shape(self, input_shape, expected_output_shape):
    """Test that the predict function returns the correct shape."""
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="multimachine")
    inputs = jnp.ones(input_shape)
    predictions = model.predict(inputs)

    for label in model.output_labels:
      self.assertEqual(predictions[label].shape, expected_output_shape)

  @parameterized.product(
      input_shape=((2,), (4, 2), (2, 3, 2)),
      input_dtype=(jnp.float32, jnp.float64),
      use_jit=(False, True),
  )
  def test_predict_rescales_mean_and_variance(
      self, input_shape, input_dtype, use_jit
  ):
    # Two equally weighted members have means 1 and 3, variance log(2).
    model_dict = {
        "version": np.array("3.2.1"),
        "input_labels": np.array(["input_a", "input_b"]),
        "output_labels": np.array(["flux_a", "flux_b"]),
        "input_mean": np.zeros((2, 2)),
        "input_std": np.ones((2, 2)),
        "output_mean": np.array([-10.0, 5.0]),
        "output_std": np.array([3.0, 0.0]),
        "variance_epsilon": np.zeros(2, dtype=np.float32),
        "num_estimators": np.array([2, 2]),
        "num_layers": np.array([1, 1]),
        "hidden_size": np.array([2, 2]),
        "activation": np.array("relu"),
    }
    for label in ("flux_a", "flux_b"):
      model_dict[f"{label}/layer_0/weight"] = np.zeros((2, 2, 2))
      model_dict[f"{label}/layer_0/bias"] = np.array([[1.0, 0.0], [3.0, 0.0]])
    with mock.patch.object(
        tglfnn_ukaea_model.tglfnn_ukaea_lib,
        "load",
        autospec=True,
        return_value=model_dict,
    ):
      model = tglfnn_ukaea_model.TGLFNNukaeaModel()
    predict = jax.jit(model.predict) if use_jit else model.predict
    predictions = predict(jnp.ones(input_shape, dtype=input_dtype))
    for label, mean, std in (("flux_a", -10.0, 3.0), ("flux_b", 5.0, 1.0)):
      result = predictions[label]
      self.assertEqual(result.shape, input_shape[:-1] + (2,))
      self.assertEqual(result.dtype, jnp.float64)
      np.testing.assert_allclose(result[..., 0], 2.0 * std + mean)
      np.testing.assert_allclose(
          result[..., 1], (1.0 + np.log(2.0)) * std**2, rtol=1e-6
      )
      self.assertTrue(np.all(result[..., 1] >= 0.0))

  @parameterized.parameters("multimachine", "step")
  def test_matches_onnx(self, machine):
    """The model reproduces the original ONNX models."""
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine=machine)
    output_stds = tglfnn_ukaea_lib.load(machine, model.version)["output_std"]
    # Reference outputs of the ONNX models, distributed with the weights.
    reference = tglfnn_ukaea_lib.load_reference(machine, model.version)
    predictions = model.predict(jnp.asarray(reference["inputs"]))
    for i, label in enumerate(model.output_labels):
      expected = reference[label]
      output_std = output_stds[i]
      self.assertEqual(predictions[label].dtype, expected.dtype)
      np.testing.assert_allclose(
          predictions[label][..., 0],
          expected[..., 0],
          rtol=0,
          atol=1e-4 * output_std,
      )
      # Where the ensemble members agree, the ONNX models' variance is only
      # defined to float32 rounding (they compute it as E[x^2] - E[x]^2).
      np.testing.assert_allclose(
          predictions[label][..., 1],
          expected[..., 1],
          rtol=1e-2,
          atol=1e-6 * output_std**2,
      )

  def test_eval_with_pointwise_jvp_exact_float64(self):
    """Verifies _eval_with_pointwise_jvp is exact to float64 precision."""
    # pylint: disable=protected-access
    rng = np.random.default_rng(0)
    inputs = jnp.asarray(rng.normal(0.0, 1.0, (3, 4)), dtype=jnp.float64)

    def _pointwise_fn(x):
      mean = jnp.sum(jnp.sin(x) * x**2, axis=-1)
      var = jnp.sum(jnp.cos(x) ** 2 + 0.1 * x, axis=-1)
      return jnp.stack([mean, var], axis=-1)

    def _wrapped(x):
      return tglfnn_ukaea_model._eval_with_pointwise_jvp(_pointwise_fn, x)

    jac_raw = jax.jacfwd(_pointwise_fn)(inputs)
    np.testing.assert_allclose(
        jax.jacfwd(_wrapped)(inputs), jac_raw, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.jacfwd(jax.jit(_wrapped))(inputs), jac_raw, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.jacrev(_wrapped)(inputs), jac_raw, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.vmap(jax.jacfwd(_wrapped))(inputs),
        jax.vmap(jax.jacfwd(_pointwise_fn))(inputs),
        rtol=1e-12,
        atol=1e-12,
    )

  def test_predict_custom_jvp_parity_multimachine(self):
    """Verifies pointwise custom_jvp matches raw AD on multimachine 3.2.1."""
    # pylint: disable=protected-access
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="multimachine")
    reference = tglfnn_ukaea_lib.load_reference("multimachine", model.version)
    inputs = jnp.asarray(reference["inputs"][:2], dtype=jnp.float64)

    def _raw_predict(x):
      return {
          label: model._predict_single_output(x, i)
          for i, label in enumerate(model.output_labels)
      }

    jac_fwd = jax.jacfwd(model.predict)(inputs)
    jac_fwd_jit = jax.jacfwd(jax.jit(model.predict))(inputs)
    jac_rev = jax.jacrev(model.predict)(inputs)
    jac_raw = jax.jacfwd(_raw_predict)(inputs)
    jac_vmap = jax.vmap(jax.jacfwd(model.predict))(inputs)
    jac_vmap_raw = jax.vmap(jax.jacfwd(_raw_predict))(inputs)

    for label in model.output_labels:
      self.assertTrue(bool(jnp.all(jnp.isfinite(jac_fwd[label]))))
      np.testing.assert_allclose(
          jac_fwd[label], jac_raw[label], rtol=1e-4, atol=1e-6
      )
      np.testing.assert_allclose(
          jac_fwd_jit[label], jac_raw[label], rtol=1e-4, atol=1e-6
      )
      np.testing.assert_allclose(
          jac_rev[label], jac_raw[label], rtol=1e-4, atol=1e-6
      )
      np.testing.assert_allclose(
          jac_vmap[label], jac_vmap_raw[label], rtol=1e-4, atol=1e-6
      )

  @parameterized.product(
      input_shape=((2,), (3, 2)),
      input_dtype=(jnp.float32, jnp.float64),
  )
  def test_predict_custom_jvp_parity_synthetic_mlp(
      self, input_shape, input_dtype
  ):
    """Verifies pointwise custom_jvp matches raw AD on a synthetic MLP."""
    # pylint: disable=protected-access
    rng = np.random.default_rng(0)
    model_dict = {
        "version": np.array("3.2.1"),
        "input_labels": np.array(["input_a", "input_b"]),
        "output_labels": np.array(["flux_a", "flux_b"]),
        "input_mean": np.array([[0.1, -0.2], [0.3, 0.4]]),
        "input_std": np.array([[1.5, 0.8], [0.9, 1.2]]),
        "output_mean": np.array([-2.0, 1.5]),
        "output_std": np.array([3.0, 2.0]),
        "variance_epsilon": np.full(2, 1e-6, dtype=np.float32),
        "num_estimators": np.array([2, 2]),
        "num_layers": np.array([2, 2]),
        "hidden_size": np.array([4, 4]),
        "activation": np.array("tanh"),
    }
    for label in ("flux_a", "flux_b"):
      model_dict[f"{label}/layer_0/weight"] = rng.normal(
          0.0, 0.5, (2, 4, 2)
      ).astype(np.float32)
      model_dict[f"{label}/layer_0/bias"] = rng.normal(0.0, 0.2, (2, 4)).astype(
          np.float32
      )
      model_dict[f"{label}/layer_1/weight"] = rng.normal(
          0.0, 0.5, (2, 2, 4)
      ).astype(np.float32)
      model_dict[f"{label}/layer_1/bias"] = rng.normal(0.0, 0.2, (2, 2)).astype(
          np.float32
      )

    with mock.patch.object(
        tglfnn_ukaea_model.tglfnn_ukaea_lib,
        "load",
        autospec=True,
        return_value=model_dict,
    ):
      model = tglfnn_ukaea_model.TGLFNNukaeaModel()

    inputs = jnp.asarray(rng.normal(0.0, 1.0, input_shape), dtype=input_dtype)

    def _raw_predict(x):
      return {
          label: model._predict_single_output(x, i)
          for i, label in enumerate(model.output_labels)
      }

    jac_fwd = jax.jacfwd(model.predict)(inputs)
    jac_fwd_jit = jax.jacfwd(jax.jit(model.predict))(inputs)
    jac_rev = jax.jacrev(model.predict)(inputs)
    jac_raw = jax.jacfwd(_raw_predict)(inputs)

    for label in model.output_labels:
      self.assertTrue(bool(jnp.all(jnp.isfinite(jac_fwd[label]))))
      np.testing.assert_allclose(
          jac_fwd[label], jac_raw[label], rtol=1e-5, atol=1e-6
      )
      np.testing.assert_allclose(
          jac_fwd_jit[label], jac_raw[label], rtol=1e-5, atol=1e-6
      )
      np.testing.assert_allclose(
          jac_rev[label], jac_raw[label], rtol=1e-5, atol=1e-6
      )

    if inputs.ndim == 2:
      jac_vmap = jax.vmap(jax.jacfwd(model.predict))(inputs)
      jac_vmap_raw = jax.vmap(jax.jacfwd(_raw_predict))(inputs)
      for label in model.output_labels:
        np.testing.assert_allclose(
            jac_vmap[label], jac_vmap_raw[label], rtol=1e-5, atol=1e-6
        )


if __name__ == "__main__":
  absltest.main()
