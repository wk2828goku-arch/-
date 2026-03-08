#!/usr/bin/env python3
"""
Gemini会話データ → Claude会話データ 移行スクリプト

Gemini形式:
{
  "contents": [
    {"role": "user", "parts": [{"text": "..."}]},
    {"role": "model", "parts": [{"text": "..."}]}
  ]
}

Claude形式:
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
"""

import json
import sys
import os
import argparse
from pathlib import Path


def extract_text_from_parts(parts: list) -> str | list:
    """Geminiのparts配列からコンテンツを抽出する"""
    text_parts = []
    content_blocks = []

    for part in parts:
        if "text" in part:
            text_parts.append(part["text"])
        elif "inline_data" in part:
            # 画像などのバイナリデータ
            data = part["inline_data"]
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": data.get("mime_type", "image/jpeg"),
                    "data": data.get("data", "")
                }
            })
        elif "file_data" in part:
            # ファイル参照 (テキストとして記録)
            file_uri = part["file_data"].get("file_uri", "")
            text_parts.append(f"[File: {file_uri}]")

    # テキストのみの場合は文字列として返す
    if text_parts and not content_blocks:
        return "\n".join(text_parts)

    # 混在している場合はコンテンツブロック配列として返す
    result = []
    if text_parts:
        result.append({"type": "text", "text": "\n".join(text_parts)})
    result.extend(content_blocks)
    return result if result else ""


def convert_role(gemini_role: str) -> str:
    """GeminiのロールをClaudeのロールに変換する"""
    role_map = {
        "user": "user",
        "model": "assistant",
        # systemはGeminiではsystem_instructionとして別管理
    }
    return role_map.get(gemini_role, gemini_role)


def convert_gemini_to_claude(gemini_data: dict) -> dict:
    """Geminiの会話データ全体をClaude形式に変換する"""
    claude_data = {}

    # system_instructionの処理
    if "system_instruction" in gemini_data:
        system_parts = gemini_data["system_instruction"].get("parts", [])
        system_content = extract_text_from_parts(system_parts)
        if system_content:
            claude_data["system"] = system_content if isinstance(system_content, str) else str(system_content)

    # contentsをmessagesに変換
    messages = []
    contents = gemini_data.get("contents", [])

    for item in contents:
        role = convert_role(item.get("role", "user"))
        parts = item.get("parts", [])
        content = extract_text_from_parts(parts)

        if content or content == "":
            messages.append({
                "role": role,
                "content": content
            })

    claude_data["messages"] = messages

    # generationConfigからモデルパラメータを変換
    if "generationConfig" in gemini_data:
        gen_config = gemini_data["generationConfig"]
        model_params = {}

        param_map = {
            "maxOutputTokens": "max_tokens",
            "temperature": "temperature",
            "topP": "top_p",
            "topK": "top_k",
        }
        for gemini_key, claude_key in param_map.items():
            if gemini_key in gen_config:
                model_params[claude_key] = gen_config[gemini_key]

        if model_params:
            claude_data["_model_params"] = model_params

    return claude_data


def migrate_file(input_path: Path, output_path: Path) -> None:
    """単一ファイルを移行する"""
    with open(input_path, "r", encoding="utf-8") as f:
        gemini_data = json.load(f)

    # リスト形式（複数会話）にも対応
    if isinstance(gemini_data, list):
        claude_data = [convert_gemini_to_claude(item) for item in gemini_data]
    else:
        claude_data = convert_gemini_to_claude(gemini_data)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(claude_data, f, ensure_ascii=False, indent=2)

    print(f"変換完了: {input_path} → {output_path}")


def migrate_directory(input_dir: Path, output_dir: Path) -> None:
    """ディレクトリ内の全JSONファイルを移行する"""
    json_files = list(input_dir.glob("**/*.json"))
    if not json_files:
        print(f"警告: {input_dir} にJSONファイルが見つかりませんでした")
        return

    for input_path in json_files:
        relative = input_path.relative_to(input_dir)
        output_path = output_dir / relative
        try:
            migrate_file(input_path, output_path)
        except Exception as e:
            print(f"エラー ({input_path}): {e}", file=sys.stderr)

    print(f"\n合計 {len(json_files)} ファイルを処理しました")


def main():
    parser = argparse.ArgumentParser(
        description="Gemini会話データをClaude形式に移行するツール"
    )
    parser.add_argument("input", help="入力ファイルまたはディレクトリのパス")
    parser.add_argument("output", help="出力ファイルまたはディレクトリのパス")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"エラー: 入力パスが存在しません: {input_path}", file=sys.stderr)
        sys.exit(1)

    if input_path.is_dir():
        migrate_directory(input_path, output_path)
    else:
        migrate_file(input_path, output_path)


if __name__ == "__main__":
    main()
