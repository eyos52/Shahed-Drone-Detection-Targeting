import os, sys, glob, shutil, argparse
import numpy as np
from PIL import Image
import onnx
import onnxruntime as rt

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='models/shahed_edge_fall26.onnx')
parser.add_argument('--calib', default='calibMix')
parser.add_argument('--out', default='out/shahed_edge_fall26')
parser.add_argument('--bits', type=int, default=8)
parser.add_argument('--iters', type=int, default=10)
args = parser.parse_args()

toolsPath = os.environ.get('TIDL_TOOLS_PATH')
if not toolsPath or not os.path.isdir(toolsPath):
    sys.exit('TIDL_TOOLS_PATH is not set. Run: export SOC=am69a; source ./setup.sh')

modelDir = os.path.join(args.out, 'model')
artifactsDir = os.path.join(args.out, 'artifacts')
shutil.rmtree(args.out, ignore_errors=True)
os.makedirs(modelDir)
os.makedirs(artifactsDir)

modelPath = os.path.join(modelDir, os.path.basename(args.model))
shutil.copy(args.model, modelPath)
onnx.shape_inference.infer_shapes_path(modelPath, modelPath)

imgFiles = sorted(glob.glob(os.path.join(args.calib, '*.jpg')) +
                  glob.glob(os.path.join(args.calib, '*.jpeg')) +
                  glob.glob(os.path.join(args.calib, '*.png')))
if not imgFiles:
    sys.exit('No calibration images in ' + args.calib)

def letterbox(img, size):
    w, h = img.size
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = img.resize((nw, nh), Image.BILINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = np.asarray(img)
    return canvas

compileOptions = {
    'tidl_tools_path': toolsPath,
    'artifacts_folder': artifactsDir,
    'tensor_bits': args.bits,
    'accuracy_level': 1,
    'debug_level': 1,
    'max_num_subgraphs': 16,
    'advanced_options:calibration_frames': len(imgFiles),
    'advanced_options:calibration_iterations': args.iters,
}

so = rt.SessionOptions()
sess = rt.InferenceSession(modelPath,
                           providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                           provider_options=[compileOptions, {}],
                           sess_options=so)
inp = sess.get_inputs()[0]
size = inp.shape[2]
print('input', inp.name, inp.shape, inp.type, 'frames', len(imgFiles), flush=True)

for i, f in enumerate(imgFiles):
    img = Image.open(f).convert('RGB')
    x = letterbox(img, size)
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    sess.run(None, {inp.name: x})
    print('frame', i + 1, '/', len(imgFiles), os.path.basename(f)[:40], flush=True)

print('---- artifacts', flush=True)
for f in sorted(os.listdir(artifactsDir)):
    print(f, os.path.getsize(os.path.join(artifactsDir, f)))
for f in glob.glob(os.path.join(artifactsDir, '*netLog.txt')):
    for line in open(f, errors='ignore'):
        if 'Version' in line and '|' in line:
            print(line.strip())
