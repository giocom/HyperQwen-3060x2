#!/bin/bash
set -e

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Q38_DIR="$ROOT_DIR/qwen3.8"
Q4_DIR="$ROOT_DIR/qwen4"

detect_active() {
    if docker ps --format '{{.Names}}' | grep -q '^qwen4-'; then
        echo "qwen4"
    elif docker ps --format '{{.Names}}' | grep -q '^hyperqwen-'; then
        echo "qwen3.8"
    else
        echo "qwen4"
    fi
}

do_down_all() {
    echo "docker down (qwen4 & qwen3.8)"
    (cd "$Q4_DIR" && docker compose down 2>/dev/null || true)
    (cd "$Q38_DIR" && docker compose --profile single down 2>/dev/null || true)
    echo "cache clear"
    sync
    echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
}

do_up() {
    local target="${1:-qwen4}"
    case "$target" in
        qwen4|4)
            (cd "$Q38_DIR" && docker compose --profile single down 2>/dev/null || true)
            echo "docker up: qwen4 ($Q4_DIR)"
            (cd "$Q4_DIR" && docker compose up -d)
            ;;
        qwen3.8|3.8|qwen38)
            (cd "$Q4_DIR" && docker compose down 2>/dev/null || true)
            echo "docker up: qwen3.8 ($Q38_DIR)"
            (cd "$Q38_DIR" && docker compose --profile single up -d)
            ;;
        *)
            echo "Unknown model: $target (use qwen4 or qwen3.8)" >&2
            exit 1
            ;;
    esac
}

do_log() {
    local target="${1:-$(detect_active)}"
    case "$target" in
        qwen4|4)
            (cd "$Q4_DIR" && docker compose logs -f)
            ;;
        qwen3.8|3.8|qwen38)
            (cd "$Q38_DIR" && docker compose --profile single logs -f)
            ;;
    esac
}

do_status() {
    docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' | grep -E 'NAMES|hyperqwen|qwen4' || true
}

ACTION="${1,,}"
TARGET="${2,,}"

case "$ACTION" in
    down)
        do_down_all
        ;;
    up)
        do_up "${TARGET:-qwen4}"
        ;;
    restart)
        TARGET="${TARGET:-$(detect_active)}"
        do_down_all
        do_up "$TARGET"
        ;;
    log|logs)
        do_log "$TARGET"
        ;;
    status|ps)
        do_status
        ;;
    *)
        echo "Usage: $0 {up|down|restart|log|status} [qwen4|qwen3.8]"
        exit 1
        ;;
esac
