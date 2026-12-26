r"""GNM 摄像头实时控制 Demo（本地 Web，端口 8771，仅监听 127.0.0.1）。

浏览器负责：摄像头采集（getUserMedia）、画面显示、Three.js 渲染 GNM Head 网格。
本机 Python 负责：GLR 关键点检测 + GMR 参数预测 + GNM 前向求顶点。

启动：
  . .\gnm-env.ps1
  & $GNMPY .\webcam_demo\server.py
然后浏览器打开 http://127.0.0.1:8771

接口：
  GET  /                  页面
  GET  /vendor/*          本地 three.js
  GET  /api/topology      三角面索引（一次）
  POST /api/frame         body=JPEG 字节 -> {params} + float32 顶点
  POST /api/params        body=JSON 参数 -> {params} + float32 顶点
  GET  /api/sample?i=1    用内置样例图跑一次（没摄像头时验收用）
"""

import argparse
import io
import json
import os
import pathlib
import socket
import ssl
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent
REPO = ROOT.parent

# 环境：缓存 + CPU 渲染不需要 LLVM（这里不渲染，只算顶点）
os.environ.setdefault('GNM_CACHE_DIR',
                      r'D:\000data\002amdyData\000gitData\gnm-env\cache')
os.environ.setdefault('GNM_PREDICTION_CACHE_DIR',
                      r'D:\000data\002amdyData\000gitData\gnm-env\cache\pred2')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ['NO_PROXY'] = ''
os.environ['no_proxy'] = ''
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from gnm.prediction.fitter import sample_data_loader  # noqa: E402
from gnm.prediction.models import catalog  # noqa: E402
from gnm.prediction.predictors import gmr, landmarks  # noqa: E402
from gnm.prediction.predictors.core import camera  # noqa: E402
from gnm.prediction.predictors.core import rectangle  # noqa: E402
from gnm.prediction.predictors.detectors import iterative_detector  # noqa: E402
from gnm.shape import gnm_numpy  # noqa: E402
from gnm.shape import gnm_landmarks  # noqa: E402

from gnm.prediction.predictors.backends import tflite  # noqa: E402

PORT = 8771
# LiteRT 默认单线程跑 ViT-Large，实测 1 线程 0.79s、8 线程 0.20s，这里固定 8 线程
NTHREADS = int(os.environ.get('GNM_THREADS', '8'))
BK = tflite.TFLiteOptions(num_threads=NTHREADS)
print('[gnm] loading models ...', flush=True)
t0 = time.time()
gnm = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V4,
                                variant=gnm_numpy.GNMVariant.HEAD)
landmark_model = landmarks.LandmarkModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.LandmarkModelPreset.EDGE_XXS, backend_options=BK)
gmr_model = gmr.GMRModel.from_remote(
    version=gnm_numpy.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD,
    preset=catalog.GMRModelPreset.VIT_LARGE,
    signature='inference_with_camera_to_image', backend_options=BK)
detector = iterative_detector.IterativeDetector(model=landmark_model)
TRIANGLES = np.asarray(gnm.triangles, dtype=np.uint32)

# ---- Body（GNM v4 BODY）按需加载：Google 只发布了 head 的 GLR/GMR，身体只能靠参数驱动 ----
BODY = {'gnm': None, 'tris': None, 'last': None}


def body_model():
  if BODY['gnm'] is None:
    print('[gnm] loading BODY model ...', flush=True)
    t = time.time()
    BODY['gnm'] = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.BODY)
    BODY['tris'] = np.asarray(BODY['gnm'].triangles, dtype=np.uint32)
    jn = list(BODY['gnm'].joint_names)
    BODY['last'] = {
        'identity': np.zeros(BODY['gnm'].identity_dim, dtype=np.float32),
        'expression': np.zeros(BODY['gnm'].expression_dim, dtype=np.float32),
        'rotations': np.zeros((BODY['gnm'].num_joints, 3), dtype=np.float32),
        'translation': np.zeros(3, dtype=np.float32),
    }
    print(f'[gnm] BODY ready in {time.time() - t:.1f}s, '
          f'{BODY["gnm"].template_vertex_positions.shape[0]} verts / '
          f'{BODY["tris"].shape[0]} tris / {len(jn)} joints', flush=True)
  return BODY['gnm']


def body_vertices(p):
  return np.asarray(body_model()(identity=p['identity'], expression=p['expression'],
                                 rotations=p['rotations'], translation=p['translation']),
                    dtype=np.float32)
print(f'[gnm] models ready in {time.time() - t0:.1f}s, '
      f'{gnm.template_vertex_positions.shape[0]} verts / {TRIANGLES.shape[0]} tris, '
      f'threads={NTHREADS}', flush=True)

# 上一次的参数，供 /api/params 微调时复用
LAST = {
    'identity': np.zeros(gnm.identity_dim, dtype=np.float32),
    'expression': np.zeros(gnm.expression_dim, dtype=np.float32),
    'rotations': np.zeros((gnm.num_joints, 3), dtype=np.float32),
    'translation': np.zeros(3, dtype=np.float32),
}


def vertices_from_params(p):
  return np.asarray(
      gnm(identity=p['identity'], expression=p['expression'],
          rotations=p['rotations'], translation=p['translation']),
      dtype=np.float32)


# 68 点稀疏关键点（iBUG 语义：36-41/42-47 眼、48-67 嘴、27-35 鼻、0-16 下颌）
# 用途：给前端算睁眼/张嘴/嘴角等「表情代理量」，驱动 VRM 角色的 blendshape
_L68 = gnm_landmarks.load_landmarks(
    gnm_landmarks.GNMLandmarksType.HEAD_SPARSE_68)
L68_IDX = np.asarray(_L68.indices, dtype=np.int64)
L68_W = np.asarray(_L68.weights, dtype=np.float32)


def l68_from_vertices(vertices):
  v = np.asarray(vertices, dtype=np.float32)
  # v[L68_IDX] -> (68, 3 顶点, 3 坐标)，权重按顶点维度加权求和
  return np.einsum('nk,nkw->nw', L68_W, v[L68_IDX]).astype(np.float32)


def head_canonical(vertices, params=None):
  """把头部网格统一成「头顶朝 +y、脸朝 +z」。

  背景：GNM 预测出来的全局朝向（rotations[0] 颈部）在正脸附近存在 180° 的二义性——
  同一张正脸照片，网络有时给 0°，有时给 ~169°，于是网页上同一颗头会突然倒过来 / 自己
  转身（用户看到的就是「头像不停地转角度」）。这里用 68 关键点做物性判定：
  眼睛必须在嘴上方。若判定为倒置，就整体做绕 X 轴 180° 旋转（y、z 取反），
  这等价于把「模型坐标系」翻回人类可见的正立姿态，几何形状完全不变。
  """
  v = np.asarray(vertices, dtype=np.float32)
  l68 = l68_from_vertices(v)
  eye_y = float(l68[36:48, 1].mean())
  mouth_y = float(l68[48:68, 1].mean())
  if eye_y < mouth_y:                      # 倒置
    v = v * np.array([1.0, -1.0, -1.0], dtype=np.float32)
    return v, True
  return v, False


def pack(vertices, params, extra=None):
  meta = {
      'n_vertices': 0 if vertices is None else int(vertices.shape[0]),
      'rotations': np.asarray(params['rotations']).round(5).tolist(),
      'identity': np.asarray(params['identity']).round(4).tolist(),
      'expression': np.asarray(params['expression']).round(4).tolist(),
      'translation': np.asarray(params['translation']).round(5).tolist(),
      'expression_norm': float(np.linalg.norm(params['expression'])),
      'identity_norm': float(np.linalg.norm(params['identity'])),
  }
  if extra:
    meta.update(extra)
  blob = json.dumps(meta).encode('utf-8')
  # JSON 头部补齐到 4 字节对齐，前端才能用 Float32Array 直接视图解析顶点
  pad = (-len(blob)) % 4
  if pad:
    blob += b' ' * pad
  head = struct.pack('<I', len(blob)) + blob
  if vertices is None:
    return head
  return head + vertices.astype('<f4').tobytes()


LAST_BOX = {'rect': None, 'xyxy': None, 'size': None}
# 时序稳定：单帧解本身是确定性的（同图重复调用完全一致），但真实视频里每帧
# 人脸位置/大小/光照都在变，直接逐帧替换参数就会「人没怎么动，模型却一直在换胖瘦/换朝向」。
# 这里做三件事：①姿态按帧低通；②identity（胖瘦）慢速低通并在 N 帧后锁定；③单帧角度变化限幅。
ID_STATE = {'n': 0, 'locked': False}


def _stabilize(p, smooth=0.45, idlock=30):
  # 第一帧不做混合：否则会从「零体型」一路长到真实体型，看起来就是模型在变胖变瘦
  if ID_STATE['n'] == 0:
    ID_STATE['n'] = 1
    return p
  if smooth >= 1 or not LAST['rotations'].size:
    return p
  same_shape = (LAST['identity'].shape == p['identity'].shape
                and LAST['rotations'].shape == p['rotations'].shape)
  if not same_shape:
    return p
  out = dict(p)
  a_rot = min(0.85, smooth + 0.1)
  out['rotations'] = LAST['rotations'] + (p['rotations'] - LAST['rotations']) * a_rot
  # 单帧限幅：最多 ~7°/帧，避免偶发跳解直接闪一下
  d = out['rotations'] - LAST['rotations']
  np.clip(d, -0.12, 0.12, out=d)
  out['rotations'] = LAST['rotations'] + d
  out['translation'] = LAST['translation'] + (p['translation'] - LAST['translation']) * min(0.9, smooth + 0.1)
  out['expression'] = LAST['expression'] + (p['expression'] - LAST['expression']) * min(0.95, smooth + 0.3)
  ID_STATE['n'] += 1
  if idlock and ID_STATE['n'] > idlock:
    ID_STATE['locked'] = True
  # identity 不能做「逐帧加权平均」：单图拟合在正脸附近存在左右翻转/胖瘦二解，
  # 两个相反的解相加会把体型平均掉（实测 |I| 会从 80 掉到 19，网格直接塌成大众脸）。
  # 所以默认只认第一帧的体型，之后锁死；?idlock=0 才逐帧更新（用于需要实时改体型的场景）。
  if idlock:
    out['identity'] = LAST['identity'].copy()
  else:
    out['identity'] = LAST['identity'] + (p['identity'] - LAST['identity']) * 0.25
  return out


# 喂给预测模型的裁剪框：尺度恒定、中心慢跟随。
# 每帧按检测框重新裁 = 每帧换一台"相机"，模型解码出不同的朝向/体型，肉眼就是头像自己在那转；
# 实测同一张图裁剪尺度一变，yaw 能跳 13°。所以这里把裁剪框锁成固定边长的正方形。
ROI_LOCK = {'side': None, 'cx': None, 'cy': None}


def reset_roi_lock():
  ROI_LOCK['side'] = ROI_LOCK['cx'] = ROI_LOCK['cy'] = None


def stable_roi_box(box, pad=1.1, follow=0.30):
  try:
    xyxy = np.asarray(box.xyxy, dtype=np.float32).reshape(-1, 4)[0]
    cx = float((xyxy[0] + xyxy[2]) / 2)
    cy = float((xyxy[1] + xyxy[3]) / 2)
    s = float(max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1])) * pad
  except Exception:
    return box
  s = max(48.0, s)
  if ROI_LOCK['side'] is None:
    ROI_LOCK['side'], ROI_LOCK['cx'], ROI_LOCK['cy'] = s, cx, cy
  else:
    ROI_LOCK['cx'] += (cx - ROI_LOCK['cx']) * follow
    ROI_LOCK['cy'] += (cy - ROI_LOCK['cy']) * follow
    # 尺度只在人明显走近/走远时改（超出 ±20% 才动，且一次只走一半）→ 平时完全恒定
    if not (0.8 <= ROI_LOCK['side'] / s <= 1.25):
      ROI_LOCK['side'] = 0.5 * ROI_LOCK['side'] + 0.5 * s
  side = ROI_LOCK['side']
  return rectangle.Rectangle(top_left=[ROI_LOCK['cx'] - side / 2, ROI_LOCK['cy'] - side / 2],
                             size=[side, side])


def predict_from_jpeg(data, detect=True, smooth=1.0, idlock=0, roi_lock=False):
  image = np.asarray(Image.open(io.BytesIO(data)).convert('RGB'), dtype=np.uint8)
  h, w = image.shape[:2]
  box = None
  if detect or LAST_BOX['rect'] is None or LAST_BOX['size'] != (w, h):
    boxes = detector.predict_from_image(image)
    if not boxes:
      LAST_BOX['rect'] = None
      return None, {'ok': False, 'reason': 'no_face'}
    box = boxes[0]
    try:
      xyxy = np.asarray(box.xyxy, dtype=np.float32).reshape(-1, 4)[0].copy()
    except Exception:
      xyxy = None
    LAST_BOX['rect'] = box
    LAST_BOX['xyxy'] = xyxy
    LAST_BOX['size'] = (w, h)
  if box is None:
    box = LAST_BOX['rect']          # 跳过检测：直接复用上一次的 Rectangle
  if roi_lock:
    box = stable_roi_box(box)       # 可选：裁剪框锁成「尺度恒定 + 中心慢跟随」（?roi=1 / ?v2=1）
  roi = gmr_model.roi_from_box(box)
  intrinsics = camera.PinholeIntrinsics.from_image_sizes([(w, h)])
  pred = gmr_model.predict_from_rois([image], [roi],
                                     camera_to_image=intrinsics.crop([roi]))
  params = {
      'identity': np.asarray(pred.identity[0], dtype=np.float32),
      'expression': np.asarray(pred.expression[0], dtype=np.float32),
      'rotations': np.asarray(pred.rotations[0], dtype=np.float32),
      'translation': np.asarray(pred.translation[0], dtype=np.float32),
  }
  params = _stabilize(params, smooth=smooth, idlock=idlock)
  for k, v in params.items():
    LAST[k] = v
  try:
    box_xyxy = np.asarray(box.xyxy, dtype=np.float32).reshape(-1, 4)[0]
  except Exception:
    box_xyxy = LAST_BOX['xyxy']
  return params, {'ok': True,
                  'box': None if box_xyxy is None else box_xyxy.round(2).tolist(),
                  'detected': bool(detect),
                  'image_size': [w, h]}


def _as_params(req, cur):
  """把前端 JSON 转成模型要求的形状（rotations 一定是 (J,3)）。"""
  p = dict(cur)
  for key in ('identity', 'expression', 'rotations', 'translation'):
    if key in req:
      arr = np.asarray(req[key], dtype=np.float32)
      if key == 'rotations':
        arr = arr.reshape(-1, 3)
      else:
        arr = arr.reshape(-1)
      p[key] = arr
  return p


class Handler(BaseHTTPRequestHandler):
  server_version = 'gnm-webcam/1.0'
  # HTTP/1.1 + Content-Length => 连接保活，浏览器不用每帧重新做一次 TLS 握手
  protocol_version = 'HTTP/1.1'
  # 单帧最长约 1s，给足空闲时间，省掉反复建连
  timeout = 60

  def log_message(self, fmt, *args):  # 安静一点
    pass

  def _send(self, code, body, ctype='application/octet-stream'):
    self.send_response(code)
    self.send_header('Content-Type', ctype)
    self.send_header('Content-Length', str(len(body)))
    self.send_header('Cache-Control', 'no-store')
    self.end_headers()
    self.wfile.write(body)

  def do_GET(self):
    path = self.path.split('?')[0]
    if path in ('/', '/index.html'):
      return self._send(200, (ROOT / 'index.html').read_bytes(),
                        'text/html; charset=utf-8')
    if path == '/api/topology':
      v = 'body' if 'variant=body' in self.path else 'head'
      if v == 'body':
        body_model()
        tris = BODY['tris']
      else:
        tris = TRIANGLES
      body = json.dumps({'variant': v, 'triangles': tris.reshape(-1).tolist()}).encode()
      return self._send(200, body, 'application/json')
    if path == '/api/body/skeleton':
      m = body_model()
      names = list(m.joint_names)
      keep = []
      for i, n in enumerate(names):
        ln = n.lower()
        if any(k in ln for k in ('neck', 'head', 'spine', 'chest', 'shoulder',
                                 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'root')):
          keep.append({'i': i, 'name': n})
      return self._send(200, json.dumps({'joints': keep,
                                         'num_joints': m.num_joints,
                                         'identity_dim': m.identity_dim,
                                         'expression_dim': m.expression_dim,
                                         'template_joints':
                                             np.asarray(m.template_joint_positions).round(3).tolist()}).encode(),
                        'application/json')
    if path == '/api/sample.jpg':
      idx = 1
      if '?i=' in self.path:
        try:
          idx = int(self.path.split('?i=')[1])
        except ValueError:
          pass
      sample = sample_data_loader.load_sample(f'single_image/image_{idx:02d}.jpg')
      buf = io.BytesIO()
      Image.fromarray(np.asarray(sample.images, dtype=np.uint8)).save(buf, format='JPEG', quality=80)
      return self._send(200, buf.getvalue(), 'image/jpeg')
    if path == '/api/sample':
      idx = 1
      if '?i=' in self.path:
        try:
          idx = int(self.path.split('?i=')[1])
        except ValueError:
          pass
      sample = sample_data_loader.load_sample(f'single_image/image_{idx:02d}.jpg')
      img = np.asarray(sample.images, dtype=np.uint8)
      buf = io.BytesIO()
      Image.fromarray(img).save(buf, format='JPEG', quality=92)
      params, info = predict_from_jpeg(buf.getvalue())
      if params is None:
        return self._send(200, json.dumps(info).encode(), 'application/json')
      verts, flipped = head_canonical(vertices_from_params(params))
      info['flip180'] = flipped
      return self._send(200, pack(verts, params, info))
    if path == '/api/health':
      return self._send(200, json.dumps({'ok': True, 'tls': self.server.socket.__class__.__name__ == 'SSLSocket',
                                         'vertices': int(LAST['identity'].shape[0]) if LAST else 0,
                                         'id_lock': ID_STATE}).encode(),
                        'application/json')
    if path == '/api/reset':
      # 重置身份锁定与时序平滑（换了人 / 想重新拟合体型时点一下）
      ID_STATE['n'] = 0
      ID_STATE['locked'] = False
      LAST['identity'] = np.zeros_like(LAST['identity'])
      reset_roi_lock()
      return self._send(200, json.dumps({'ok': True, 'reset': True}).encode(), 'application/json')
    if path.startswith('/vendor/'):
      f = (REPO / 'docs' / path.lstrip('/')).resolve()
      if f.is_file():
        ctype = 'application/javascript; charset=utf-8'
        return self._send(200, f.read_bytes(), ctype)
    # 3D 角色素材预览页 + 素材静态目录（avatars/ 不在 docs 下，单独映射）
    if path in ('/vrm', '/vrm.html'):
      return self._send(200, (ROOT / 'vrm.html').read_bytes(),
                        'text/html; charset=utf-8')
    if path in ('/avatar_preview', '/avatar_preview.html', '/avatars/'):
      return self._send(200, (ROOT / 'avatar_preview.html').read_bytes(),
                        'text/html; charset=utf-8')
    if path.startswith('/avatars/'):
      f = (ROOT / 'avatars' / path[len('/avatars/'):]).resolve()
      try:
        f.relative_to((ROOT / 'avatars').resolve())
      except ValueError:
        return self._send(403, b'forbidden', 'text/plain')
      if f.is_file():
        ext = f.suffix.lower()
        ctype = {'.glb': 'model/gltf-binary', '.gltf': 'model/gltf+json',
                 '.vrm': 'model/gltf-binary', '.obj': 'text/plain; charset=utf-8',
                 '.json': 'application/json', '.md': 'text/markdown; charset=utf-8',
                 '.png': 'image/png', '.jpg': 'image/jpeg'}.get(ext, 'application/octet-stream')
        return self._send(200, f.read_bytes(), ctype)
    return self._send(404, b'not found', 'text/plain')

  def do_POST(self):
    n = int(self.headers.get('Content-Length', '0'))
    body = self.rfile.read(n)
    path = self.path.split('?')[0]
    if path == '/api/frame':
      t0 = time.time()
      # detect=0：跳过人脸检测，沿用上一次的框（省 ~0.08s，跟丢时前端会自动回退到整帧）
      detect = 'detect=0' not in self.path
      want_l68 = 'l68=1' in self.path
      want_verts = 'verts=0' not in self.path
      # 默认 = 初版基线：不平滑、不锁 identity、不锁 ROI、不做朝向规范化，逐帧直传。
      # 想单独开某项：?smooth=0.45 / ?idlock=30 / ?roi=1 / ?canon=1；?v2=1 一键开全部稳定项。
      smooth = 1.0
      idlock = 0
      roi_lock = False
      canon = False
      if 'v2=1' in self.path:
        smooth, idlock, roi_lock, canon = 0.45, 30, True, True
      for kv in self.path.split('?')[-1].split('&'):
        if kv.startswith('smooth='):
          try: smooth = float(kv[7:])
          except ValueError: pass
        elif kv.startswith('idlock='):
          try: idlock = int(kv[7:])
          except ValueError: pass
        elif kv.startswith('roi='):
          roi_lock = kv[4:] not in ('0',)
        elif kv.startswith('canon='):
          canon = kv[6:] not in ('0',)
        elif kv.startswith('relock='):
          ID_STATE['n'] = 0; ID_STATE['locked'] = False
          reset_roi_lock()
      params, info = predict_from_jpeg(body, detect=detect, smooth=smooth,
                                       idlock=idlock, roi_lock=roi_lock)
      if params is None:
        return self._send(200, json.dumps(info).encode(), 'application/json')
      vertices = vertices_from_params(params)
      if canon:
        vertices, flipped = head_canonical(vertices)   # 可选：把 180° 倒置帧转正
        info['flip180'] = flipped
      info['latency_ms'] = int((time.time() - t0) * 1000)
      if want_l68:
        info['l68'] = l68_from_vertices(vertices).round(4).reshape(-1).tolist()
      # verts=0：只要参数/关键点（驱动 VRM 角色时不需要 214KB 的 GNM 顶点）
      return self._send(200, pack(vertices if want_verts else None, params, info))
    if path == '/api/params':
      req = json.loads(body or b'{}')
      p = _as_params(req, LAST)
      LAST.update(p)
      verts = vertices_from_params(p)
      if 'canon=1' in self.path:            # 只有显式要求才做朝向规范化
        verts, _ = head_canonical(verts)
      return self._send(200, pack(verts, p, {'ok': True}))
    if path == '/api/body/params':
      req = json.loads(body or b'{}')
      body_model()
      p = _as_params(req, BODY['last'])
      BODY['last'] = p
      verts = body_vertices(p)
      return self._send(200, pack(verts, p, {'ok': True, 'variant': 'body'}))
    return self._send(404, b'not found', 'text/plain')


def _lan_ips():
  ips = []
  try:
    import socket
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
      ip = info[4][0]
      if ip not in ips and not ip.startswith('127.'):
        ips.append(ip)
  except Exception:
    pass
  return ips


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('--host', default='0.0.0.0')
  ap.add_argument('--port', type=int, default=PORT)
  ap.add_argument('--cert', default=str(pathlib.Path(__file__).parent / 'cert.pfx'))
  ap.add_argument('--cert-pass', default='gnm-demo')
  ap.add_argument('--http', action='store_true', help='强制明文 HTTP（局域网访问时浏览器会禁用摄像头）')
  ap.add_argument('--also-http', type=int, default=8780,
                  help='同一进程额外开一个明文 HTTP 端口（方便浏览器默认 http 时也能打开，0=关闭）')
  args = ap.parse_args()

  scheme = 'http'
  srv = ThreadingHTTPServer((args.host, args.port), Handler)
  cert_pem = pathlib.Path(args.cert).with_suffix('.pem')
  key_pem = cert_pem.with_name('key.pem')
  if not args.http and cert_pem.is_file() and key_pem.is_file():
    try:
      ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
      ctx.minimum_version = ssl.TLSVersion.TLSv1_2
      ctx.load_cert_chain(str(cert_pem), str(key_pem))
      srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
      scheme = 'https'
    except Exception as e:
      print(f'[gnm] TLS 启用失败，回退 HTTP：{e}', flush=True)

  addrs = ['127.0.0.1'] + _lan_ips()
  print(f'[gnm] 本机：{scheme}://127.0.0.1:{args.port}/', flush=True)
  if args.host in ('0.0.0.0', ''):
    for ip in addrs[1:]:
      note = '' if scheme == 'https' else '  (明文 http：浏览器会禁用摄像头，仅能看页面/样例)'
      print(f'[gnm] 局域网：{scheme}://{ip}:{args.port}/{note}', flush=True)
  else:
    print(f'[gnm] 绑定 {args.host}:{args.port}', flush=True)

  # 明文 HTTP 备用端口：浏览器把 192.168.x.x:port 当 http 打开时不至于「拒绝连接」
  if args.also_http and scheme == 'https':
    try:
      plain = ThreadingHTTPServer((args.host, args.also_http), Handler)
      threading.Thread(target=plain.serve_forever, daemon=True).start()
      print(f'[gnm] 同进程 HTTP 备用：http://127.0.0.1:{args.also_http}/ 与 '
            f'http://<局域网IP>:{args.also_http}/  (仅预览/样例，摄像头需 https)', flush=True)
    except Exception as e:
      print(f'[gnm] HTTP 备用端口 {args.also_http} 未启用：{e}', flush=True)

  print('[gnm] Ctrl+C 停止', flush=True)
  srv.serve_forever()
