# run-benchmarks.sh 사용 시 (venv와 필요 패키지 자동 설치됨)
OPENAI_API_KEY="sk-dummy" ./run-benchmarks.sh \
  --base-url http://127.0.0.1:8080/v1/chat/completions \
  --model qwen4-35b-a3b \
  --concurrency 4 \
  --preset standard \
  --bg
