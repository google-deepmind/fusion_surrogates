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

  @parameterized.named_parameters(
      dict(testcase_name="predict", transform=lambda fn: fn),
      dict(testcase_name="jacfwd", transform=jax.jacfwd),
      dict(testcase_name="jacrev", transform=jax.jacrev),
  )
  def test_float32_matmuls_use_highest_precision(self, transform):
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="multimachine")
    inputs = jnp.ones((len(model.input_labels),), dtype=jnp.float64)
    closed_jaxpr = jax.make_jaxpr(transform(model.predict))(inputs)
    closed_jaxpr_type = type(closed_jaxpr)
    jaxpr_type = type(closed_jaxpr.jaxpr)

    dot_eqns = []
    stack = [closed_jaxpr.jaxpr]
    while stack:
      jaxpr = stack.pop()
      for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
          dot_eqns.append(eqn)
        for param in eqn.params.values():
          if isinstance(param, closed_jaxpr_type):
            stack.append(param.jaxpr)
          elif isinstance(param, jaxpr_type):
            stack.append(param)

    self.assertNotEmpty(dot_eqns)
    for eqn in dot_eqns:
      self.assertEqual(
          eqn.params["precision"],
          (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
      )
      for outvar in eqn.outvars:
        self.assertEqual(outvar.aval.dtype, jnp.float32)


  @parameterized.parameters(False, True)
  def test_predict_return_variance_false_matches_mean_and_jvp(self, use_jit):
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="multimachine")
    inputs = jnp.ones((5, len(model.input_labels)), dtype=jnp.float64)
    tangents = jnp.ones_like(inputs)

    def predict_mean_only(x):
      return model.predict(x, return_variance=False)

    def predict_with_var(x):
      preds = model.predict(x, return_variance=True)
      return {k: v[..., 0] for k, v in preds.items()}

    fn_no_var = jax.jit(predict_mean_only) if use_jit else predict_mean_only
    fn_with_var = jax.jit(predict_with_var) if use_jit else predict_with_var

    y_no_var, dy_no_var = jax.jvp(fn_no_var, (inputs,), (tangents,))
    y_with_var, dy_with_var = jax.jvp(fn_with_var, (inputs,), (tangents,))

    for label in model.output_labels:
      self.assertEqual(y_no_var[label].shape, (5,))
      self.assertEqual(y_no_var[label].dtype, jnp.float64)
      np.testing.assert_allclose(y_no_var[label], y_with_var[label])
      np.testing.assert_allclose(dy_no_var[label], dy_with_var[label])

  def test_predict_return_variance_false_drops_variance_ops_in_hlo(self):
    model = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="multimachine")
    inputs = jnp.ones((5, len(model.input_labels)), dtype=jnp.float64)
    tangents = jnp.ones_like(inputs)

    def predict_mean_only(x):
      return model.predict(x, return_variance=False)

    primal_hlo = jax.jit(predict_mean_only).lower(inputs).compile().as_text()
    jvp_hlo = (
        jax.jit(lambda x, t: jax.jvp(predict_mean_only, (x,), (t,)))
        .lower(inputs, tangents)
        .compile()
        .as_text()
    )
    for hlo in (primal_hlo, jvp_hlo):
      self.assertNotIn("softplus", hlo)
      self.assertNotIn("log-plus-one", hlo)


if __name__ == "__main__":
  absltest.main()
