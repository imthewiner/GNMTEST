r"""GNM 手动测试脚本（Head / Body）：加载模型 -> 生成网格 -> 导出 OBJ + 渲染 PNG。

用法（在已载入 gnm-env.ps1 的 PowerShell 里）：
  & $GNMPY .\manual_test.py --what head
  & $GNMPY .\manual_test.py --what body
  & $GNMPY .\manual_test.py --what both      # 默认

产物默认写到 .\output\：
  head_template.obj / head_demo.png
  body_template.obj / body_demo.png
"""

import argparse
import os
import pathlib
import time

# 渲染走 CPU 的 llvm_ad_rgb，需要 LLVM-C.dll（由 gnm-env.ps1 设好 DRJIT_LIBLLVM_PATH）
os.environ.setdefault(
    'DRJIT_LIBLLVM_PATH',
    r'D:\000data\002amdyData\000gitData\gnm-env\llvm-c\LLVM-C.dll',
)
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import trimesh
from gnm.shape import gnm_numpy


def load_gnm(variant):
  t0 = time.time()
  gnm = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4, variant=variant
  )
  print(f'[{variant}] loaded in {time.time() - t0:.1f}s '
        f'(vertices={gnm.template_vertex_positions.shape[0]})')
  return gnm


def render_png(vertices, faces, out_png, up_hint='y'):
  """用 Mitsuba CPU 后端把网格渲染成 PNG（三点光 + 自动取景）。"""
  import mitsuba as mi

  mi.set_variant('llvm_ad_rgb')
  v = np.asarray(vertices, dtype=np.float32)
  f = np.asarray(faces, dtype=np.uint32)

  center = v.mean(axis=0)
  radius = float(np.linalg.norm(v - center, axis=1).max())
  # 按包围盒自动取景：竖屏 3:4，按高度/宽度取更严格的一侧
  fov_deg = 32.0
  half_h = 0.5 * float(v[:, 1].max() - v[:, 1].min())
  half_w = 0.5 * float(max(v[:, 0].max() - v[:, 0].min(),
                         v[:, 2].max() - v[:, 2].min()))
  tan_half = np.tan(np.deg2rad(fov_deg) / 2)
  dist = 1.15 * max(half_h, half_w / (720 / 960)) / tan_half

  # 先落一个临时 OBJ，再用 mitsuba 的 obj 插件载入（绕开 mi.Mesh 张量 API 差异）
  tmp_obj = pathlib.Path(out_png).with_suffix('.render.obj')
  tmp_obj.parent.mkdir(parents=True, exist_ok=True)
  trimesh.Trimesh(v, f, process=False).export(str(tmp_obj))

  up = [0.0, 1.0, 0.0] if up_hint == 'y' else [0.0, 0.0, 1.0]
  origin = center + np.array([0.34, 0.04, 1.0]) / 1.055 * dist
  to_world = mi.ScalarTransform4f.look_at(origin=origin, target=center, up=up)

  scene = mi.load_dict({
      'type': 'scene',
      'integrator': {'type': 'path', 'max_depth': 4},
      'sensor': {
          'type': 'perspective',
          'fov': 32,
          'to_world': to_world,
          'film': {'type': 'hdrfilm', 'width': 720, 'height': 960,
                   'rfilter': {'type': 'gaussian'}},
          'sampler': {'type': 'independent', 'sample_count': 32},
      },
      'mesh': {
          'type': 'obj',
          'filename': str(tmp_obj),
          'bsdf': {
              'type': 'diffuse',
              'reflectance': {'type': 'rgb', 'value': [0.82, 0.78, 0.74]},
          },
      },
      'key': {
          'type': 'point',
          'position': (center + np.array([-1.0, 1.2, 1.6]) * radius).tolist(),
          'intensity': {'type': 'rgb', 'value': [6.0 * radius**2] * 3},
      },
      'fill': {
          'type': 'point',
          'position': (center + np.array([1.4, 0.2, 1.2]) * radius).tolist(),
          'intensity': {'type': 'rgb', 'value': [2.5 * radius**2] * 3},
      },
      'env': {
          'type': 'constant',
          'radiance': {'type': 'rgb', 'value': [0.25, 0.27, 0.3]},
      },
  })
  img = mi.render(scene, spp=32)
  bmp = np.clip(np.asarray(img) ** (1 / 2.2), 0, 1) * 255
  pathlib.Path(out_png).parent.mkdir(parents=True, exist_ok=True)
  from PIL import Image
  Image.fromarray(bmp.astype(np.uint8)).save(out_png)
  tmp_obj.unlink(missing_ok=True)
  print(f'rendered -> {out_png}')


def run_head(out_dir):
  gnm = load_gnm(gnm_numpy.GNMVariant.HEAD)
  rng = np.random.default_rng(0)
  identity = np.zeros(gnm.identity_dim, dtype=np.float32)
  # 前 6 个身份分量给一点变化，避免和模板完全一样
  identity[:6] = rng.standard_normal(6) * 0.6
  expression = np.zeros(gnm.expression_dim, dtype=np.float32)
  rotations = np.zeros((gnm.num_joints, 3), dtype=np.float32)
  rotations[1, 1] = np.deg2rad(12)  # head joint 轻微侧转
  vertices = gnm(identity=identity, expression=expression, rotations=rotations)
  trimesh.Trimesh(vertices, gnm.triangles, process=False).export(
      str(out_dir / 'head_template.obj'))
  print('exported ->', out_dir / 'head_template.obj')
  render_png(vertices, gnm.triangles, out_dir / 'head_demo.png')


def run_body(out_dir):
  from gnm.shape import gnm_utils

  gnm = load_gnm(gnm_numpy.GNMVariant.BODY)
  rng = np.random.default_rng(0)
  identity = np.zeros(gnm.identity_dim, dtype=np.float32)
  indices = gnm_utils.region_to_component_indices_map(
      gnm_utils.BasisType.IDENTITY, gnm)
  # 骨架比例用相关 PCA 采样，体表/脸/手用独立残差
  skeletal = indices['skel']
  identity[skeletal] = (
      rng.standard_normal(len(skeletal)).astype(np.float32)
      @ gnm.skeletal_pca_mapping)
  for region in ('body', 'face', 'hand'):
    if region in indices:
      idx = indices[region]
      identity[idx] = rng.standard_normal(len(idx)) * 0.8
  vertices = gnm(identity=identity)
  trimesh.Trimesh(vertices, gnm.triangles, process=False).export(
      str(out_dir / 'body_template.obj'))
  print('exported ->', out_dir / 'body_template.obj')
  render_png(vertices, gnm.triangles, out_dir / 'body_demo.png')


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--what', choices=['head', 'body', 'both'], default='both')
  parser.add_argument('--out', default='output')
  args = parser.parse_args()
  out_dir = pathlib.Path(args.out)
  out_dir.mkdir(parents=True, exist_ok=True)
  if args.what in ('head', 'both'):
    run_head(out_dir)
  if args.what in ('body', 'both'):
    run_body(out_dir)


if __name__ == '__main__':
  main()
