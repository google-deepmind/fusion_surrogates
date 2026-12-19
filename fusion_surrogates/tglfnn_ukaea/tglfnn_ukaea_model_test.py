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

import pathlib
import tempfile
from unittest import mock
import warnings

from absl.testing import absltest
from absl.testing import parameterized
from fusion_surrogates.tglfnn_ukaea import tglfnn_ukaea_model
import jax
import jax.numpy as jnp
import numpy as np
import tglfnn_ukaea as tglfnn_ukaea_lib

jax.config.update("jax_enable_x64", True)


def _make_synthetic_resnet_v42_dict(
    n_ensemble: int = 2,
    n_inputs: int = 4,
    seed: int = 0,
) -> dict[str, np.ndarray]:
  """Builds a small synthetic `resnet_v42` archive with heterogeneous fluxes."""
  rng = np.random.default_rng(seed)
  flux_specs = [
      ("efe_gb", "mish", 1, 4, 3, 0.0),
      ("pfi_gb", "gelu", 2, 6, 4, np.nan),
  ]
  fluxes = [spec[0] for spec in flux_specs]
  n_out = len(fluxes)
  arrays: dict[str, np.ndarray] = {
      "version": np.array("5.0.99"),
      "model_name": np.array("synthetic_resnet_v42"),
      "architecture": np.array("resnet_v42"),
      "input_labels": np.array(["RMIN_LOC", "XNUE", "BETAE", "RLTS_1"]),
      "output_labels": np.array(fluxes),
      "input_mean": np.zeros((n_out, n_inputs), dtype=np.float64),
      "input_std": np.ones((n_out, n_inputs), dtype=np.float64),
      "input_log10_mask": np.tile(
          np.array([False, True, True, False]), (n_out, 1)
      ),
      "input_log10_floor": np.full(n_out, 1e-8, dtype=np.float32),
      "output_mean": np.zeros(n_out, dtype=np.float64),
      "output_std": np.ones(n_out, dtype=np.float64),
      "asinh_scale": np.ones(n_out, dtype=np.float32),
      "asinh_clip": np.tile(
          np.array([-7.0, 7.0], dtype=np.float32), (n_out, 1)
      ),
      "clamp_mean_min": np.array(
          [spec[5] for spec in flux_specs], dtype=np.float32
      ),
      "variance_epsilon": np.full(n_out, 1e-6, dtype=np.float32),
      "layer_norm_epsilon": np.full(n_out, 1e-5, dtype=np.float32),
      "num_estimators": np.full(n_out, n_ensemble, dtype=np.int64),
      "num_blocks": np.array([spec[2] for spec in flux_specs], dtype=np.int64),
      "hidden_size": np.array([spec[3] for spec in flux_specs], dtype=np.int64),
      "activation": np.array([spec[1] for spec in flux_specs]),
  }

  def _w(out_dim: int, in_dim: int) -> np.ndarray:
    return rng.normal(0.0, 0.2, (n_ensemble, out_dim, in_dim)).astype(
        np.float32
    )

  def _b(out_dim: int) -> np.ndarray:
    return rng.normal(0.0, 0.1, (n_ensemble, out_dim)).astype(np.float32)

  n_cal_feats = 1 + n_inputs + 2 + 5 + 1 + 2 + 3
  for flux, _, num_blocks, hidden, head_hidden, _ in flux_specs:
    arrays[f"{flux}/inp/weight"] = _w(hidden, n_inputs)
    arrays[f"{flux}/inp/bias"] = _b(hidden)
    for b in range(num_blocks):
      arrays[f"{flux}/block_{b}/norm/weight"] = np.ones(
          (n_ensemble, hidden), dtype=np.float32
      )
      arrays[f"{flux}/block_{b}/norm/bias"] = np.zeros(
          (n_ensemble, hidden), dtype=np.float32
      )
      arrays[f"{flux}/block_{b}/linear1/weight"] = _w(hidden, hidden)
      arrays[f"{flux}/block_{b}/linear1/bias"] = _b(hidden)
      arrays[f"{flux}/block_{b}/linear2/weight"] = _w(hidden, hidden)
      arrays[f"{flux}/block_{b}/linear2/bias"] = _b(hidden)
    arrays[f"{flux}/norm/weight"] = np.ones(
        (n_ensemble, hidden), dtype=np.float32
    )
    arrays[f"{flux}/norm/bias"] = np.zeros(
        (n_ensemble, hidden), dtype=np.float32
    )
    for head in ("mean", "var"):
      arrays[f"{flux}/{head}_head_0/weight"] = _w(head_hidden, hidden)
      arrays[f"{flux}/{head}_head_0/bias"] = _b(head_hidden)
      arrays[f"{flux}/{head}_head_2/weight"] = _w(1, head_hidden)
      arrays[f"{flux}/{head}_head_2/bias"] = _b(1)

    cal = f"{flux}/cal"
    arrays[f"{cal}/theta"] = rng.normal(0.0, 0.05, (n_cal_feats,)).astype(
        np.float32
    )
    arrays[f"{cal}/aux_mean"] = np.zeros(2, dtype=np.float32)
    arrays[f"{cal}/aux_std"] = np.ones(2, dtype=np.float32)
    arrays[f"{cal}/rmin_idx"] = np.int64(0)
    arrays[f"{cal}/betae_idx"] = np.int64(2)
    arrays[f"{cal}/var_floor"] = np.float32(1e-6)
    arrays[f"{cal}/z_clip"] = np.array([-5.0, 5.0], dtype=np.float32)
    arrays[f"{cal}/aux_mean_floor"] = np.float32(1e-3)
    arrays[f"{cal}/aux_clip"] = np.array([-5.0, 5.0], dtype=np.float32)
    arrays[f"{cal}/mag_scale"] = np.float32(0.5)
    arrays[f"{cal}/mag_knots"] = np.array(
        [0.0, 0.5, 1.5, 3.0, 5.0], dtype=np.float32
    )
    arrays[f"{cal}/near_zero_scale"] = np.float32(0.2)
    arrays[f"{cal}/neg_scale"] = np.float32(0.2)
    arrays[f"{cal}/neg_clip"] = np.array([-10.0, 10.0], dtype=np.float32)
    arrays[f"{cal}/betae_floor"] = np.float32(1e-8)
    arrays[f"{cal}/oc70_ramp"] = np.array([0.70, 0.15], dtype=np.float32)
    arrays[f"{cal}/oc85_ramp"] = np.array([0.85, 0.10], dtype=np.float32)
    arrays[f"{cal}/lowb_oc_rmin_ramp"] = np.array(
        [0.70, 0.15], dtype=np.float32
    )
    arrays[f"{cal}/lowb_oc_betae_ramp"] = np.array(
        [-2.5, 0.5], dtype=np.float32
    )
    arrays[f"{cal}/eta_clip"] = np.array([-4.0, 4.0], dtype=np.float32)
    arrays[f"{cal}/var_clip"] = np.array([1e-6, 1e6], dtype=np.float32)

  return arrays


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

  @parameterized.product(
      input_shape=((4,), (5, 4), (2, 3, 4)),
      input_dtype=(jnp.float32, jnp.float64),
      use_jit=(False, True),
  )
  def test_resnet_v42_model_path_shapes_and_clamping(
      self, input_shape, input_dtype, use_jit
  ):
    """Tests `resnet_v42` via `model_path` with heterogeneous per-flux nets."""
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "synthetic_5.0.99.npz"
      np.savez(npz_path, **model_dict)
      model = tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", model_path=npz_path
      )

    self.assertEqual(model.architecture, "resnet_v42")
    self.assertEqual(model.version, "5.0.99")
    self.assertEqual(model.n_ensemble, 2)

    predict = jax.jit(model.predict) if use_jit else model.predict
    inputs = jnp.full(input_shape, 0.5, dtype=input_dtype)
    predictions = predict(inputs)
    for label in model.output_labels:
      result = predictions[label]
      self.assertEqual(result.shape, input_shape[:-1] + (2,))
      self.assertEqual(result.dtype, jnp.float64)
      self.assertTrue(bool(jnp.all(jnp.isfinite(result))))
      self.assertTrue(bool(jnp.all(result[..., 1] >= 0.0)))
    self.assertTrue(bool(jnp.all(predictions["efe_gb"][..., 0] >= 0.0)))

  def test_resnet_v42_x64_disabled_no_warnings(self):
    """Tests `resnet_v42` under `jax_enable_x64=False` without warnings."""
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "synthetic_5.0.99.npz"
      np.savez(npz_path, **model_dict)
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with jax.enable_x64(False):
          model = tglfnn_ukaea_model.TGLFNNukaeaModel(
              machine="step", model_path=npz_path
          )
          inputs = jnp.full((3, 4), 0.5, dtype=jnp.float32)
          predictions = jax.jit(model.predict)(inputs)

    trunc_warnings = [w for w in caught if "float64" in str(w.message).lower()]
    self.assertEmpty(trunc_warnings)
    for label in model.output_labels:
      result = predictions[label]
      self.assertEqual(result.dtype, jnp.float32)
      self.assertEqual(result.shape, (3, 2))
      self.assertTrue(bool(jnp.all(jnp.isfinite(result))))

  def test_resnet_v42_autodiff_finite_on_edge_inputs(self):
    """Ensures `resnet_v42` produces finite, exact Jacobians."""
    # pylint: disable=protected-access
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "synthetic_5.0.99.npz"
      np.savez(npz_path, **model_dict)
      model = tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", model_path=npz_path
      )

    # Includes non-positive log10 inputs (XNUE, BETAE) and varying signs.
    test_points = jnp.array(
        [
            [0.5, 1e-3, 1e-2, 2.0],
            [0.8, 0.0, -1e-4, -1.0],
            [0.2, 1e-10, 1e-10, 0.0],
        ],
        dtype=jnp.float64,
    )

    def _means_and_vars(x):
      preds = model.predict(x)
      return jnp.concatenate(
          [preds[label] for label in model.output_labels], axis=-1
      )

    jac = jax.jit(jax.vmap(jax.jacfwd(_means_and_vars)))(test_points)
    self.assertTrue(bool(jnp.all(jnp.isfinite(jac))))

    # Check transpose consistency through custom_jvp (jacfwd vs jacrev).
    x_pt = test_points[0]
    jac_fwd = jax.jit(jax.jacfwd(_means_and_vars))(x_pt)
    jac_rev = jax.jit(jax.jacrev(_means_and_vars))(x_pt)
    np.testing.assert_allclose(jac_fwd, jac_rev, rtol=1e-5, atol=1e-5)

    # Check against independent ground-truth jacfwd bypassing custom_jvp.
    def _raw_means_and_vars(x):
      x32 = jnp.asarray(x, dtype=jnp.float32)
      outs = [
          model._predict_resnet_v42_flux(x32, i)
          for i in range(len(model._resnet_fluxes))
      ]
      return jnp.concatenate(outs, axis=-1).astype(jnp.float64)

    jac_raw = jax.jit(jax.jacfwd(_raw_means_and_vars))(x_pt)
    np.testing.assert_allclose(jac_fwd, jac_raw, rtol=1e-4, atol=1e-4)

  def test_resnet_v42_jacfwd_of_jit_predict_parity(self):
    """Verifies `jax.jacfwd(jax.jit(model.predict))` matches raw `jacfwd`."""
    # pylint: disable=protected-access
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "synthetic_5.0.99.npz"
      np.savez(npz_path, **model_dict)
      model = tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", model_path=npz_path
      )

    test_points = jnp.array(
        [
            [0.5, 1e-3, 1e-2, 2.0],
            [0.7, 5e-3, 2e-2, 1.5],
        ],
        dtype=jnp.float64,
    )

    def _raw_predict(x):
      x32 = jnp.asarray(x, dtype=jnp.float32)
      return {
          fl.label: model._predict_resnet_v42_flux(x32, i).astype(jnp.float64)
          for i, fl in enumerate(model._resnet_fluxes)
      }

    jac_jit_predict = jax.jacfwd(jax.jit(model.predict))(test_points)
    jac_raw_predict = jax.jacfwd(_raw_predict)(test_points)
    for label in model.output_labels:
      np.testing.assert_allclose(
          jac_jit_predict[label],
          jac_raw_predict[label],
          rtol=1e-4,
          atol=1e-4,
      )

  def test_version_and_model_path_mutually_exclusive(self):
    """Checks that specifying both `version` and `model_path` raises."""
    with self.assertRaisesRegex(ValueError, "Cannot specify both"):
      tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", version="5.0.2", model_path="/tmp/fake.npz"
      )

  @parameterized.parameters(
      "asinh_scale",
      "efe_gb/inp/weight",
      "efe_gb/block_0/linear1/weight",
      "pfi_gb/cal/theta",
  )
  def test_resnet_v42_missing_keys_raises_value_error(self, missing_key):
    """Checks missing `resnet_v42` archive keys raise an explicit ValueError."""
    model_dict = _make_synthetic_resnet_v42_dict()
    del model_dict[missing_key]
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "incomplete.npz"
      np.savez(npz_path, **model_dict)
      with self.assertRaisesRegex(
          ValueError, f"Missing required resnet_v42.*{missing_key}"
      ):
        tglfnn_ukaea_model.TGLFNNukaeaModel(machine="step", model_path=npz_path)

  def test_resnet_v42_float32_compute_with_float64_inputs(self):
    """Checks `resnet_v42` matmuls run in float32+HIGHEST under x64=True."""
    self.assertTrue(jax.config.jax_enable_x64)
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      npz_path = pathlib.Path(tmpdir) / "synthetic_5.0.99.npz"
      np.savez(npz_path, **model_dict)
      model = tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", model_path=npz_path
      )

    inputs = jnp.ones((4, 4), dtype=jnp.float64)

    def _iter_eqns(jaxpr):
      for eqn in jaxpr.eqns:
        yield eqn
        for val in eqn.params.values():
          if isinstance(val, jax.extend.core.ClosedJaxpr):
            yield from _iter_eqns(val.jaxpr)
          elif isinstance(val, jax.extend.core.Jaxpr):
            yield from _iter_eqns(val)

    for closed_jaxpr in (
        jax.make_jaxpr(model.predict)(inputs),
        jax.make_jaxpr(jax.jacfwd(model.predict))(inputs),
    ):
      dot_eqns = [
          eqn
          for eqn in _iter_eqns(closed_jaxpr.jaxpr)
          if eqn.primitive.name == "dot_general"
      ]
      self.assertNotEmpty(dot_eqns)
      for eqn in dot_eqns:
        self.assertEqual(
            eqn.params["precision"],
            (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
        )
        for outvar in eqn.outvars:
          self.assertEqual(outvar.aval.dtype, jnp.float32)

    preds = model.predict(inputs)
    for flux in preds.values():
      self.assertEqual(flux.dtype, jnp.float64)

  def test_hash_and_eq_distinguishes_version_and_path(self):
    """Checks `__hash__` and `__eq__` distinguish `model_path` values."""
    model_dict = _make_synthetic_resnet_v42_dict()
    with tempfile.TemporaryDirectory() as tmpdir:
      p1 = pathlib.Path(tmpdir) / "a.npz"
      p2 = pathlib.Path(tmpdir) / "b.npz"
      np.savez(p1, **model_dict)
      np.savez(p2, **model_dict)
      m1 = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="step", model_path=p1)
      m1_copy = tglfnn_ukaea_model.TGLFNNukaeaModel(
          machine="step", model_path=p1
      )
      m2 = tglfnn_ukaea_model.TGLFNNukaeaModel(machine="step", model_path=p2)
      self.assertEqual(m1, m1_copy)
      self.assertEqual(hash(m1), hash(m1_copy))
      self.assertNotEqual(m1, m2)

  @parameterized.parameters("multimachine", "step")
  def test_matches_onnx(self, machine):
    """The model reproduces the original ONNX models for all versions."""
    for version in tglfnn_ukaea_lib.available_versions(machine):
      with self.subTest(machine=machine, version=version):
        model = tglfnn_ukaea_model.TGLFNNukaeaModel(
            machine=machine, version=version
        )
        params = tglfnn_ukaea_lib.load(machine, model.version)
        output_stds = params["output_std"]
        # Reference outputs of the ONNX models, distributed with the weights.
        reference = tglfnn_ukaea_lib.load_reference(machine, model.version)
        predictions = model.predict(jnp.asarray(reference["inputs"]))
        for i, label in enumerate(model.output_labels):
          expected = reference[label]
          self.assertEqual(predictions[label].dtype, jnp.float64)
          if model.architecture == "resnet_v42":
            mean_rel_err = np.max(
                np.abs(predictions[label][..., 0] - expected[..., 0])
                / np.maximum(np.abs(expected[..., 0]), 1.0)
            )
            var_rel_err = np.max(
                np.abs(predictions[label][..., 1] - expected[..., 1])
                / np.maximum(np.abs(expected[..., 1]), 2e-3)
            )
            self.assertLess(mean_rel_err, 1e-4)
            self.assertLess(var_rel_err, 1e-2)
          else:
            output_std = output_stds[i]
            self.assertEqual(predictions[label].dtype, expected.dtype)
            np.testing.assert_allclose(
                predictions[label][..., 0],
                expected[..., 0],
                rtol=0,
                atol=1e-4 * output_std,
            )
            # Where the ensemble members agree, the ONNX models' variance is
            # only defined to float32 rounding (they compute it as
            # E[x^2] - E[x]^2).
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


if __name__ == "__main__":
  absltest.main()
