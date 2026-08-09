#!/usr/bin/env bash
# 추론에 필요한 PIDNet 모델 정의를 받아온다.
#
# lane_seg/dsbuild/segmenter.py 가 PIDNet 공식 레포의 models.pidnet 을 쓴다.
# 레포 자체(574MB, figs 89MB)는 커밋하지 않으므로 여기서 받는다.
#
# 추론에 실제로 필요한 건 models/pidnet.py 와 models/model_utils.py 뿐이다.
# 학습용 파일(datasets/, tools/)은 쓰지 않으므로 건드리지 않는다.
#
# 사용: bash setup_pidnet.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDNET_DIR="${HERE}/PIDNet"
PIDNET_COMMIT="4c158cf24ce432f0a8cb43364fae38d93cee0dc3"

if [ -d "${PIDNET_DIR}/.git" ]; then
    echo "이미 있다: ${PIDNET_DIR}"
else
    echo "PIDNet 클론 중... (약 600MB, 몇 분 걸린다)"
    git clone https://github.com/XuJiacong/PIDNet.git "${PIDNET_DIR}"
    git -C "${PIDNET_DIR}" checkout --quiet "${PIDNET_COMMIT}"
fi

echo "확인 중..."
python3 - "$PIDNET_DIR" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import models
model = models.pidnet.get_pred_model('pidnet-s', 6)
total = sum(p.numel() for p in model.parameters())
print(f'  PIDNet-S 생성 OK (파라미터 {total/1e6:.1f}M)')
PY

echo
echo "완료. 이제 차선 인식 노드를 쓸 수 있다:"
echo "  ros2 launch lane_main seg_lane_main.launch.py"
