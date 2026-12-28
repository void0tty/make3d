#!/bin/zsh
# Sets up make3d: the two engines, their Python packages, then the AI models. Safe to run again; it resumes.
#   ./setup.sh         everything (about 26 GB of models)
#   ./setup.sh --code  engines and packages only, no models
emulate -L zsh
set -eu
ROOT=${0:A:h}
cd $ROOT

[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { print -u2 "make3d needs a Mac with Apple silicon."; exit 1 }
command -v uv >/dev/null || { print -u2 "uv is missing. Install it with: brew install uv"; exit 1 }
command -v git >/dev/null || { print -u2 "git is missing. Install it with: xcode-select --install"; exit 1 }
[[ -x /Applications/Blender.app/Contents/MacOS/Blender ]] || print "Blender is not in /Applications yet. Get it from https://www.blender.org/download/"

engine() {  # folder, repository, the commit make3d was tested with
  [[ -d $1/.git ]] || git clone --filter=blob:none --no-checkout $2 $1
  [[ $(git -C $1 rev-parse HEAD) == $3 && -e $1/LICENSE ]] || git -C $1 checkout --quiet --detach $3
}
engine engine https://github.com/dgrauet/Hunyuan3D-2.1-mlx.git 496afdaf952511895a0a5afcc92114eb53621ae9
engine detail https://github.com/dgrauet/Direct3D-V3-mlx.git 25e9b4ca2349309becf5ddd1a5a7234ccddcced5

[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
[[ -x detail/.venv/bin/python ]] || uv venv --python 3.12 detail/.venv
uv pip install --python detail/.venv/bin/python -r requirements-detail.txt

if [[ ${1:-} != --code ]]; then
  print "\nHunyuan3D 2.1 (15 GB)"
  caffeinate -i .venv/bin/python -u download.py
  print "\nDirect3D-V3"
  caffeinate -i .venv/bin/python -u download.py --detail
  if [[ ! -s weights/dinov3-vith16plus/model.safetensors ]]; then
    print "\nDINOv3 needs Meta's approval, once:"
    print "  1. Accept the licence at https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m"
    print "  2. In another Terminal window: $ROOT/.venv/bin/hf auth login"
    print "This waits and carries on by itself. Ctrl-C is fine too: without DINOv3, make3d skips the fine detail step."
    caffeinate -i .venv/bin/python -u wait_dinov3.py
  fi
fi
print "\nReady. Try: $ROOT/make3d picture.png"
