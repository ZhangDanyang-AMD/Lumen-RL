#!/bin/bash
# Auto-resume supervisor: 容器崩了自动从最新checkpoint重启，直到接近1000步。
#
# 用法（在训练目录下后台运行）:
#   cd /dev/shm/xdai-w1-last5-final-20261203
#   nohup ./auto_resume_supervisor.sh > /dev/null 2>&1 &
#
# 前提:
#   - train-config.yaml 中 resume: true
#   - launch_w1_training.py 存在且可执行
#   - checkpoint 目录 ckpt/ 下有 latest_checkpointed_iteration.txt
#
# 行为:
#   - 每次启动前备份 train.log（launch脚本会用 'w' 覆盖）
#   - launch_w1_training.py 用 Popen 非阻塞，所以用 docker wait 阻塞等容器退出
#   - 容器退出后等 15s 再重启（避免连续崩溃风暴）
#   - 最多重启 60 次
#   - checkpoint >= 990 时停止（接近 1000 步目标）

cd /dev/shm/xdai-w1-last5-final-20261203
for i in $(seq 1 60); do
  LAST=$(cat ckpt/latest_checkpointed_iteration.txt 2>/dev/null || echo 0)
  if [ "${LAST:-0}" -ge 990 ]; then echo "$(date) checkpoint达$LAST, 接近1000, 停止" >> supervisor.log; break; fi
  # 备份上一轮train.log (launch脚本会用'w'覆盖)
  [ -f train.log ] && cp train.log "train-run${i}-from${LAST}.log"
  echo "$(date) [#$i] 启动, 从checkpoint step=$LAST resume" >> supervisor.log
  docker rm -f xdai-w1-last5-train-v1 2>/dev/null
  rm -f launch-receipt.json
  python3 launch_w1_training.py >> launcher.log 2>&1   # Popen非阻塞, 秒返回
  # 等容器真正起来 (最多180s等receipt)
  for w in $(seq 1 180); do [ -f launch-receipt.json ] && break; sleep 1; done
  sleep 10
  # 阻塞直到容器退出
  docker wait xdai-w1-last5-train-v1 >> supervisor.log 2>&1
  echo "$(date) [#$i] 容器退出 (exit above)" >> supervisor.log
  sleep 15
done
echo "$(date) supervisor结束" >> supervisor.log
