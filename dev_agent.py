#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dev Agent MVP

A semi-automatic development agent that turns a product requirement document
into implementation plans, source code, tests, and review checklist.

Usage:

    export LLM_API_KEY="your_api_key"
    export LLM_BASE_URL="https://api.openai.com/v1"
    export LLM_MODEL="your_model_name"

    python dev_agent.py --requirement requirements.md
    python dev_agent.py --requirement requirements.md --source ./src
    python dev_agent.py --requirement requirements.md --output ./agent_output

The API must be compatible with:
POST /chat/completions
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


MAX_FILE_CHARS = 12000
MAX_TOTAL_SOURCE_CHARS = 60000
DEFAULT_OUTPUT_DIR = "agent_output"


@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.2
    timeout: int = 120


class DevAgentError(Exception):
    pass


def read_text_file(path: Path) -> str:
    if not path.exists():
        raise DevAgentError(f"File not found: {path}")
    if not path.is_file():
        raise DevAgentError(f"Not a file: {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def is_probably_text_file(path: Path) -> bool:
    ignored_dirs = {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "dist",
        "build",
        ".next",
        ".idea",
        ".vscode",
    }

    if any(part in ignored_dirs for part in path.parts):
        return False

    allowed_suffixes = {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".go",
        ".rs",
        ".cpp",
        ".c",
        ".h",
        ".hpp",
        ".cs",
        ".php",
        ".rb",
        ".swift",
        ".kt",
        ".scala",
        ".html",
        ".css",
        ".scss",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".md",
        ".txt",
        ".sql",
        ".sh",
        ".env.example",
    }

    return path.suffix.lower() in allowed_suffixes or path.name.endswith(".env.example")


def collect_source_context(source_dir: Optional[Path]) -> str:
    if source_dir is None:
        return ""

    if not source_dir.exists():
        raise DevAgentError(f"Source directory not found: {source_dir}")

    if not source_dir.is_dir():
        raise DevAgentError(f"Source path is not a directory: {source_dir}")

    chunks: List[str] = []
    total_chars = 0

    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if not is_probably_text_file(path):
            continue

        rel_path = path.relative_to(source_dir)
        content = path.read_text(encoding="utf-8", errors="replace")

        if len(content) > MAX_FILE_CHARS:
            content = content[:MAX_FILE_CHARS] + "\n\n[TRUNCATED]\n"

        block = f"\n\n--- FILE: {rel_path} ---\n{content}"

        if total_chars + len(block) > MAX_TOTAL_SOURCE_CHARS:
            chunks.append("\n\n[Source context truncated due to size limit]\n")
            break

        chunks.append(block)
        total_chars += len(block)

    return "".join(chunks)


def load_config() -> LLMConfig:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    model = os.getenv("LLM_MODEL", "").strip()

    if not api_key:
        raise DevAgentError("Missing environment variable: LLM_API_KEY")
    if not model:
        raise DevAgentError("Missing environment variable: LLM_MODEL")

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )


def call_llm(
    config: LLMConfig,
    messages: List[Dict[str, str]],
    response_format: Optional[Dict[str, str]] = None,
    max_retries: int = 3,
) -> str:
    url = f"{config.base_url}/chat/completions"

    payload: Dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
    }

    if response_format is not None:
        payload["response_format"] = response_format

    body = json.dumps(payload).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    last_error: Optional[str] = None

    for attempt in range(1, max_retries + 1):
        request = urllib.request.Request(
            url=url,
            data=body,
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=config.timeout) as response:
                raw = response.read().decode("utf-8")
                data = json.loads(raw)

                choices = data.get("choices", [])
                if not choices:
                    raise DevAgentError(f"No choices returned: {raw}")

                message = choices[0].get("message", {})
                content = message.get("content", "")

                if not content:
                    raise DevAgentError(f"Empty content returned: {raw}")

                return content

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace")
            last_error = f"HTTP {e.code}: {error_body}"

        except urllib.error.URLError as e:
            last_error = f"URL error: {e}"

        except TimeoutError:
            last_error = "Request timeout"

        except json.JSONDecodeError as e:
            last_error = f"Invalid JSON response: {e}"

        if attempt < max_retries:
            time.sleep(2 * attempt)

    raise DevAgentError(f"LLM request failed after retries. Last error: {last_error}")


def extract_json_object(text: str) -> Dict[str, Any]:
    """
    Parse JSON from model output.

    The model is instructed to return pure JSON, but this function also handles
    accidental markdown fences.
    """
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise DevAgentError(f"Cannot parse JSON from model output:\n{cleaned}")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise DevAgentError("Expected JSON object from model output")

    return parsed


def sanitize_relative_path(raw_path: str) -> Path:
    path = Path(raw_path)

    if path.is_absolute():
        raise DevAgentError(f"Absolute paths are not allowed: {raw_path}")

    if ".." in path.parts:
        raise DevAgentError(f"Parent path traversal is not allowed: {raw_path}")

    if str(path).strip() == "":
        raise DevAgentError("Empty file path is not allowed")

    return path


def system_prompt() -> str:
    return """
You are a senior software engineer and development agent.

Rules:
1. Be concrete and implementation-oriented.
2. Prefer small, maintainable, testable code.
3. Do not invent existing files when source context is provided.
4. When asked to output JSON, output JSON only.
5. Generated file paths must be relative paths.
6. Do not include markdown fences inside JSON string fields unless the field is specifically source code.
""".strip()


def analyze_requirement(config: LLMConfig, requirement: str, source_context: str) -> Dict[str, Any]:
    user_prompt = f"""
Analyze the following product requirement and optional source code context.

Return JSON with this schema:

{{
  "summary": "short summary",
  "goals": ["goal 1"],
  "non_goals": ["non-goal 1"],
  "user_stories": ["story 1"],
  "acceptance_criteria": ["criterion 1"],
  "risks": ["risk 1"],
  "assumptions": ["assumption 1"]
}}

Requirement:
{requirement}

Source context:
{source_context if source_context else "[No existing source context provided]"}
""".strip()

    content = call_llm(
        config=config,
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    return extract_json_object(content)


def create_task_plan(
    config: LLMConfig,
    requirement: str,
    source_context: str,
    analysis: Dict[str, Any],
) -> Dict[str, Any]:
    user_prompt = f"""
Create a technical implementation plan.

Return JSON with this schema:

{{
  "architecture": "high-level architecture",
  "tasks": [
    {{
      "id": "T1",
      "title": "task title",
      "description": "task description",
      "files_to_create_or_modify": ["relative/path.ext"],
      "dependencies": []
    }}
  ],
  "data_model": "data model if applicable",
  "api_design": "API design if applicable",
  "test_strategy": "test strategy"
}}

Requirement:
{requirement}

Requirement analysis:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Source context:
{source_context if source_context else "[No existing source context provided]"}
""".strip()

    content = call_llm(
        config=config,
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    return extract_json_object(content)


def generate_files(
    config: LLMConfig,
    requirement: str,
    source_context: str,
    analysis: Dict[str, Any],
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    user_prompt = f"""
Generate source files for the implementation.

Return JSON with this schema:

{{
  "files": [
    {{
      "path": "relative/path.ext",
      "purpose": "why this file exists",
      "content": "complete file content"
    }}
  ],
  "notes": ["note 1"]
}}

Important:
- File content must be complete.
- Do not omit imports.
- Do not use placeholders like TODO unless truly unavoidable.
- Generated code should be runnable or directly usable.
- If modifying an existing codebase is risky due to missing context, create standalone files under generated/ instead.

Requirement:
{requirement}

Requirement analysis:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Technical plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Source context:
{source_context if source_context else "[No existing source context provided]"}
""".strip()

    content = call_llm(
        config=config,
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    return extract_json_object(content)


def generate_tests(
    config: LLMConfig,
    requirement: str,
    analysis: Dict[str, Any],
    plan: Dict[str, Any],
    generated_files: Dict[str, Any],
) -> Dict[str, Any]:
    user_prompt = f"""
Generate test files for the implementation.

Return JSON with this schema:

{{
  "files": [
    {{
      "path": "relative/path.ext",
      "purpose": "why this test file exists",
      "content": "complete test file content"
    }}
  ],
  "manual_test_cases": [
    "manual test case 1"
  ]
}}

Requirement:
{requirement}

Requirement analysis:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Technical plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Generated implementation files:
{json.dumps(generated_files, ensure_ascii=False, indent=2)}
""".strip()

    content = call_llm(
        config=config,
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    return extract_json_object(content)


def generate_review(
    config: LLMConfig,
    requirement: str,
    analysis: Dict[str, Any],
    plan: Dict[str, Any],
    generated_files: Dict[str, Any],
    test_files: Dict[str, Any],
) -> Dict[str, Any]:
    user_prompt = f"""
Review the generated implementation.

Return JSON with this schema:

{{
  "review_summary": "summary",
  "checklist": [
    {{
      "item": "review item",
      "status": "pass|warning|fail",
      "reason": "reason"
    }}
  ],
  "potential_bugs": ["bug 1"],
  "security_notes": ["security note 1"],
  "next_steps": ["step 1"]
}}

Requirement:
{requirement}

Requirement analysis:
{json.dumps(analysis, ensure_ascii=False, indent=2)}

Technical plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Generated implementation files:
{json.dumps(generated_files, ensure_ascii=False, indent=2)}

Generated test files:
{json.dumps(test_files, ensure_ascii=False, indent=2)}
""".strip()

    content = call_llm(
        config=config,
        messages=[
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    return extract_json_object(content)


def save_json(output_dir: Path, filename: str, data: Dict[str, Any]) -> None:
    write_text_file(
        output_dir / filename,
        json.dumps(data, ensure_ascii=False, indent=2),
    )


def save_generated_files(output_dir: Path, section: str, payload: Dict[str, Any]) -> None:
    files = payload.get("files", [])

    if not isinstance(files, list):
        raise DevAgentError(f"{section}.files must be a list")

    base_dir = output_dir / section

    for file_obj in files:
        if not isinstance(file_obj, dict):
            raise DevAgentError(f"Invalid file object in {section}: {file_obj}")

        raw_path = str(file_obj.get("path", "")).strip()
        content = str(file_obj.get("content", ""))

        rel_path = sanitize_relative_path(raw_path)
        target_path = base_dir / rel_path

        write_text_file(target_path, content)


def format_list(values: Any) -> str:
    if not isinstance(values, list) or not values:
        return "- None"
    return "\n".join(f"- {value}" for value in values)


def format_tasks(tasks: Any) -> str:
    if not isinstance(tasks, list) or not tasks:
        return "- None"

    lines: List[str] = []

    for task in tasks:
        if not isinstance(task, dict):
            continue

        task_id = task.get("id", "")
        title = task.get("title", "")
        description = task.get("description", "")
        files = task.get("files_to_create_or_modify", [])

        lines.append(f"### {task_id} {title}".strip())
        lines.append("")
        lines.append(description)
        lines.append("")
        lines.append("Files:")
        lines.append(format_list(files))
        lines.append("")

    return "\n".join(lines).strip()


def build_report(
    requirement_path: Path,
    analysis: Dict[str, Any],
    plan: Dict[str, Any],
    generated_files: Dict[str, Any],
    test_files: Dict[str, Any],
    review: Dict[str, Any],
) -> str:
    implementation_paths = [
        item.get("path", "")
        for item in generated_files.get("files", [])
        if isinstance(item, dict)
    ]

    test_paths = [
        item.get("path", "")
        for item in test_files.get("files", [])
        if isinstance(item, dict)
    ]

    checklist_rows = []
    for item in review.get("checklist", []):
        if isinstance(item, dict):
            checklist_rows.append(
                f"- [{item.get('status', 'unknown')}] {item.get('item', '')}: {item.get('reason', '')}"
            )

    report = f"""
# Dev Agent Report

## Input

Requirement file: `{requirement_path}`

## Requirement Summary

{analysis.get("summary", "")}

## Goals

{format_list(analysis.get("goals", []))}

## Acceptance Criteria

{format_list(analysis.get("acceptance_criteria", []))}

## Architecture

{plan.get("architecture", "")}

## Tasks

{format_tasks(plan.get("tasks", []))}

## Generated Implementation Files

{format_list(implementation_paths)}

## Generated Test Files

{format_list(test_paths)}

## Review Summary

{review.get("review_summary", "")}

## Review Checklist

{chr(10).join(checklist_rows) if checklist_rows else "- No checklist returned."}

## Potential Bugs

{format_list(review.get("potential_bugs", []))}

## Security Notes

{format_list(review.get("security_notes", []))}

## Next Steps

{format_list(review.get("next_steps", []))}
""".strip()

    return report + "\n"


def run_agent(requirement_path: Path, source_dir: Optional[Path], output_dir: Path) -> None:
    config = load_config()

    requirement = read_text_file(requirement_path)
    source_context = collect_source_context(source_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Analyzing requirement...")
    analysis = analyze_requirement(config, requirement, source_context)
    save_json(output_dir, "01_requirement_analysis.json", analysis)

    print("[2/6] Creating technical task plan...")
    plan = create_task_plan(config, requirement, source_context, analysis)
    save_json(output_dir, "02_task_plan.json", plan)

    print("[3/6] Generating implementation files...")
    generated_files = generate_files(config, requirement, source_context, analysis, plan)
    save_json(output_dir, "03_generated_files.json", generated_files)
    save_generated_files(output_dir, "implementation", generated_files)

    print("[4/6] Generating tests...")
    test_files = generate_tests(config, requirement, analysis, plan, generated_files)
    save_json(output_dir, "04_generated_tests.json", test_files)
    save_generated_files(output_dir, "tests", test_files)

    print("[5/6] Reviewing generated output...")
    review = generate_review(config, requirement, analysis, plan, generated_files, test_files)
    save_json(output_dir, "05_review.json", review)

    print("[6/6] Writing report...")
    report = build_report(
        requirement_path=requirement_path,
        analysis=analysis,
        plan=plan,
        generated_files=generated_files,
        test_files=test_files,
        review=review,
    )
    write_text_file(output_dir / "REPORT.md", report)

    print("")
    print("Done.")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Report: {(output_dir / 'REPORT.md').resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semi-automatic development agent: requirement to code, tests, and review."
    )

    parser.add_argument(
        "--requirement",
        required=True,
        help="Path to requirement markdown/text file.",
    )

    parser.add_argument(
        "--source",
        default=None,
        help="Optional existing source directory to provide context.",
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    requirement_path = Path(args.requirement).expanduser().resolve()
    source_dir = Path(args.source).expanduser().resolve() if args.source else None
    output_dir = Path(args.output).expanduser().resolve()

    try:
        run_agent(
            requirement_path=requirement_path,
            source_dir=source_dir,
            output_dir=output_dir,
        )
        return 0

    except DevAgentError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
