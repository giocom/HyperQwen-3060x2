# run-benchmarks.sh 사용 시 (venv와 필요 패키지 자동 설치됨)
OPENAI_API_KEY="sk-dummy" ./run-benchmarks.sh \
  --base-url http://127.0.0.1:18020/v1/chat/completions \
  --model qwen3.8-27b \
  --concurrency 4 \
  --preset standard \
  --bg
