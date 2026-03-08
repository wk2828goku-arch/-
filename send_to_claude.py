#!/usr/bin/env python3
"""
変換済みのClaude形式データをAnthropicAPIに送信して続きの会話を行うスクリプト
"""

import json
import sys
import os
import argparse
import anthropic


def load_claude_data(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def send_to_claude(data: dict, new_user_message: str | None = None) -> str:
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY 環境変数から自動取得

    system = data.get("system")
    messages = list(data.get("messages", []))
    model_params = data.get("_model_params", {})

    # 新しいユーザーメッセージを追加（指定された場合）
    if new_user_message:
        messages.append({"role": "user", "content": new_user_message})

    # APIパラメータを組み立て
    kwargs = {
        "model": "claude-opus-4-6",
        "max_tokens": model_params.get("max_tokens", 2048),
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    # temperatureはAnthropicAPIでもサポート
    if "temperature" in model_params:
        kwargs["temperature"] = model_params["temperature"]

    print(f"送信するメッセージ数: {len(messages)}")
    print(f"モデル: {kwargs['model']}")
    print("-" * 50)

    # ストリーミングで応答を取得
    with client.messages.stream(**kwargs) as stream:
        print("Claudeの応答:")
        full_text = ""
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_text += text

    print("\n" + "-" * 50)
    final = stream.get_final_message()
    print(f"使用トークン: 入力={final.usage.input_tokens}, 出力={final.usage.output_tokens}")

    return full_text


def main():
    parser = argparse.ArgumentParser(
        description="Claude形式の会話データをAnthropicAPIに送信する"
    )
    parser.add_argument("input", help="Claude形式のJSONファイルパス")
    parser.add_argument(
        "--message", "-m",
        help="追加する新しいユーザーメッセージ（省略すると既存の会話をそのまま送信）",
        default=None
    )
    parser.add_argument(
        "--output", "-o",
        help="応答を保存するJSONファイルパス（省略時は保存しない）",
        default=None
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("エラー: ANTHROPIC_API_KEY 環境変数が設定されていません", file=sys.stderr)
        sys.exit(1)

    data = load_claude_data(args.input)
    response_text = send_to_claude(data, args.message)

    if args.output:
        # 応答を含む会話全体を保存
        messages = list(data.get("messages", []))
        if args.message:
            messages.append({"role": "user", "content": args.message})
        messages.append({"role": "assistant", "content": response_text})

        output_data = {
            "system": data.get("system"),
            "messages": messages,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"会話を保存しました: {args.output}")


if __name__ == "__main__":
    main()
