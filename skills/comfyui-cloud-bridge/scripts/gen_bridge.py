#!/usr/bin/env python3
"""
comfyui-cloud-bridge: Agent-native, zero-hardcoding generation bridge for local ComfyUI
and arbitrary cloud generation REST APIs.

Pure Python standard library (zero third-party dependencies).
Provides thin runtime primitives so an AI agent can autonomously:
  1. discover  - Probe local ComfyUI nodes/models, local workflow JSONs, and cloud API env vars.
  2. inspect   - Summarize any ComfyUI workflow JSON (nodes, editable inputs, links).
  3. upload    - Upload reference images/masks/media to a local ComfyUI server.
  4. run-comfy - Patch any ComfyUI API JSON dynamically, execute, poll, and download outputs.
  5. run-cloud - Submit & optionally poll any cloud generation REST API without platform lock-in.
  6. self-test - End-to-end verification using an in-process mock ComfyUI + cloud HTTP server.
"""

from __future__ import annotations

import argparse
import base64
import copy
import http.server
import json
import mimetypes
import os
import pathlib
import random
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_COMFY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
DEFAULT_USER_AGENT = "comfyui-cloud-bridge/1.0"

# Common cloud env var prefixes/names probed during discovery (presence only; values never logged)
KNOWN_CLOUD_ENV_HINTS = [
    "COMFY_CLOUD_API_KEY",
    "RUNNINGHUB_API_KEY",
    "FAL_KEY",
    "MINIMAX_API_KEY",
    "REPLICATE_API_TOKEN",
    "LIBLIB_ACCESS_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "SILICONFLOW_API_KEY",
    "TOGETHER_API_KEY",
    "WAVESPEED_API_KEY",
    "RUNWARE_API_KEY",
]

# Common ComfyUI loader node -> model input field mapping for inventory discovery
MODEL_LOADER_FIELDS = {
    "CheckpointLoaderSimple": ("checkpoints", "ckpt_name"),
    "CheckpointLoader": ("checkpoints", "ckpt_name"),
    "UNETLoader": ("diffusion_models", "unet_name"),
    "DiffusionModelLoader": ("diffusion_models", "model_name"),
    "LoraLoader": ("loras", "lora_name"),
    "LoraLoaderModelOnly": ("loras", "lora_name"),
    "VAELoader": ("vae", "vae_name"),
    "CLIPLoader": ("clip", "clip_name"),
    "DualCLIPLoader": ("clip", "clip_name1"),
    "ControlNetLoader": ("controlnet", "control_net_name"),
    "UpscaleModelLoader": ("upscale_models", "model_name"),
}

MATTING_NODE_KEYWORDS = ("birefnet", "rmbg", "rembg", "matting", "layerdiffuse", "alpha", "inspyrenet")
VIDEO_NODE_KEYWORDS = ("video", "i2v", "t2v", "h3", "wan", "ltx", "animate", "vhs_", "first_last")
LAYOUT_NODE_KEYWORDS = ("layout", "bbox", "bounding", "moss", "gligen", "regional")


def _http_request(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    data: Optional[bytes] = None,
    timeout: float = 30.0,
) -> Tuple[int, Dict[str, str], bytes]:
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return status, resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp else b""
        raise RuntimeError(
            f"HTTP {exc.code} {method} {url}: {body.decode('utf-8', errors='replace')[:400]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection failed for {url}: {exc.reason}") from exc


def _http_json(
    url: str,
    method: str = "GET",
    headers: Optional[Dict[str, str]] = None,
    payload: Optional[Any] = None,
    timeout: float = 30.0,
) -> Any:
    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    _, _, raw = _http_request(url, method=method, headers=req_headers, data=data, timeout=timeout)
    return json.loads(raw.decode("utf-8"))


def _encode_multipart_file(
    field_name: str,
    file_path: pathlib.Path,
    extra_fields: Optional[Dict[str, str]] = None,
) -> Tuple[bytes, str]:
    boundary = f"----ComfyBridge{uuid.uuid4().hex}"
    parts: List[bytes] = []
    if extra_fields:
        for k, v in extra_fields.items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )
    mime_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    file_bytes = file_path.read_bytes()
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _extract_combo_options(input_spec: Any) -> List[str]:
    if isinstance(input_spec, list) and input_spec:
        first = input_spec[0]
        if isinstance(first, list):
            return [str(x) for x in first]
    return []


def _parse_typed_value(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    if text.lower() in ("true", "false", "null") or text[0] in ('{', '[', '"'):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return raw
    try:
        if "." in text or "e" in text.lower():
            return float(text)
        return int(text)
    except ValueError:
        return raw


def _get_dot_path(obj: Any, path: str) -> Any:
    """Resolve simple dot/index paths like 'data.outputs.0.url'."""
    cur = obj
    for part in path.split("."):
        if not part:
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            if part not in cur:
                return None
            cur = cur[part]
        else:
            return None
    return cur


def _is_ui_workflow_format(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("nodes"), list) and "links" in data


def cmd_discover(args: argparse.Namespace) -> Dict[str, Any]:
    comfy_url = args.comfy_url.rstrip("/")
    report: Dict[str, Any] = {
        "comfyui": {
            "url": comfy_url,
            "reachable": False,
            "error": None,
            "node_count": 0,
            "models": {},
            "capability_nodes": {
                "matting_or_alpha": [],
                "video_or_animation": [],
                "layout_or_control": [],
            },
        },
        "local_workflows": [],
        "workflow_catalog": None,
        "configured_cloud_env_vars": [],
    }

    # 1. Probe ComfyUI /object_info
    try:
        obj_info = _http_json(f"{comfy_url}/object_info", timeout=args.timeout)
        if isinstance(obj_info, dict):
            report["comfyui"]["reachable"] = True
            report["comfyui"]["node_count"] = len(obj_info)
            models: Dict[str, List[str]] = {}
            for node_name, (category, field_name) in MODEL_LOADER_FIELDS.items():
                node_spec = obj_info.get(node_name)
                if not isinstance(node_spec, dict):
                    continue
                req_inputs = node_spec.get("input", {}).get("required", {})
                if field_name in req_inputs:
                    opts = _extract_combo_options(req_inputs[field_name])
                    if opts:
                        existing = set(models.get(category, []))
                        existing.update(opts)
                        models[category] = sorted(existing)
            report["comfyui"]["models"] = models

            matting_nodes: List[str] = []
            video_nodes: List[str] = []
            layout_nodes: List[str] = []
            for node_name in sorted(obj_info.keys()):
                low = node_name.lower()
                if any(k in low for k in MATTING_NODE_KEYWORDS):
                    matting_nodes.append(node_name)
                if any(k in low for k in VIDEO_NODE_KEYWORDS):
                    video_nodes.append(node_name)
                if any(k in low for k in LAYOUT_NODE_KEYWORDS):
                    layout_nodes.append(node_name)
            report["comfyui"]["capability_nodes"] = {
                "matting_or_alpha": matting_nodes[:40],
                "video_or_animation": video_nodes[:40],
                "layout_or_control": layout_nodes[:40],
            }
    except Exception as exc:
        report["comfyui"]["error"] = str(exc)

    # 2. Scan local workflow directory if provided (including optional catalog.json)
    if args.workflows_dir:
        wf_dir = pathlib.Path(args.workflows_dir)
        if wf_dir.is_dir():
            catalog_path = wf_dir / "catalog.json"
            if catalog_path.is_file():
                try:
                    report["workflow_catalog"] = json.loads(catalog_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    report["workflow_catalog"] = {"error": str(exc)}
            for p in sorted(wf_dir.rglob("*.json")):
                if p.name == "catalog.json":
                    continue
                entry: Dict[str, Any] = {"path": str(p), "name": p.name, "format": "unknown"}
                try:
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if _is_ui_workflow_format(raw):
                        entry["format"] = "comfyui_ui_graph"
                        entry["node_count"] = len(raw.get("nodes", []))
                    elif isinstance(raw, dict) and any(
                        isinstance(v, dict) and "class_type" in v for v in raw.values()
                    ):
                        entry["format"] = "comfyui_api_prompt"
                        entry["node_count"] = len(raw)
                        entry["class_types"] = sorted(
                            {
                                v.get("class_type", "")
                                for v in raw.values()
                                if isinstance(v, dict) and v.get("class_type")
                            }
                        )
                except Exception as exc:
                    entry["error"] = str(exc)
                report["local_workflows"].append(entry)

    # 3. Check configured cloud API env vars (presence only, NEVER expose values)
    present_envs: List[str] = []
    for k in KNOWN_CLOUD_ENV_HINTS:
        if os.environ.get(k):
            present_envs.append(k)
    for k in sorted(os.environ.keys()):
        if k in present_envs:
            continue
        if (k.endswith("_API_KEY") or k.endswith("_API_TOKEN")) and os.environ.get(k):
            present_envs.append(k)
    report["configured_cloud_env_vars"] = present_envs
    return report


def cmd_inspect(args: argparse.Namespace) -> Dict[str, Any]:
    wf_path = pathlib.Path(args.workflow)
    raw = json.loads(wf_path.read_text(encoding="utf-8"))

    if _is_ui_workflow_format(raw):
        return {
            "path": str(wf_path),
            "format": "comfyui_ui_graph",
            "api_ready": False,
            "warning": (
                "This JSON is in ComfyUI UI graph format (top-level 'nodes' list). "
                "Export in API format from ComfyUI (File -> Export (API)) to run via /prompt."
            ),
            "node_count": len(raw.get("nodes", [])),
            "node_types": sorted({str(n.get("type", "")) for n in raw.get("nodes", []) if isinstance(n, dict)}),
        }

    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported workflow JSON structure in {wf_path}")

    nodes_summary: List[Dict[str, Any]] = []
    for node_id, node in raw.items():
        if not isinstance(node, dict) or "class_type" not in node:
            continue
        inputs = node.get("inputs", {})
        editable: Dict[str, Any] = {}
        links: Dict[str, Any] = {}
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], (str, int)) and isinstance(v[1], int):
                    links[k] = {"from_node": str(v[0]), "output_slot": v[1]}
                else:
                    editable[k] = v
        meta = node.get("_meta", {}) if isinstance(node.get("_meta"), dict) else {}
        nodes_summary.append(
            {
                "id": str(node_id),
                "class_type": node.get("class_type"),
                "title": meta.get("title", ""),
                "editable_inputs": editable,
                "linked_inputs": links,
            }
        )

    return {
        "path": str(wf_path),
        "format": "comfyui_api_prompt",
        "api_ready": True,
        "node_count": len(nodes_summary),
        "nodes": nodes_summary,
    }


def cmd_upload(args: argparse.Namespace) -> Dict[str, Any]:
    comfy_url = args.comfy_url.rstrip("/")
    file_path = pathlib.Path(args.file)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    extra = {"overwrite": "true" if args.overwrite else "false"}
    if args.subfolder:
        extra["subfolder"] = args.subfolder
    if args.type:
        extra["type"] = args.type
    body, content_type = _encode_multipart_file("image", file_path, extra_fields=extra)
    _, _, raw = _http_request(
        f"{comfy_url}/upload/image",
        method="POST",
        headers={"Content-Type": content_type},
        data=body,
        timeout=args.timeout,
    )
    resp = json.loads(raw.decode("utf-8"))
    return {
        "uploaded_from": str(file_path),
        "comfyui_response": resp,
    }


def _apply_workflow_patches(
    workflow: Dict[str, Any],
    set_overrides: Optional[List[str]] = None,
    patch_json_path: Optional[str] = None,
    randomize_seeds: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    wf = copy.deepcopy(workflow)
    applied: List[str] = []

    if randomize_seeds:
        for node_id, node in wf.items():
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                for field in ("seed", "noise_seed"):
                    if field in inputs and isinstance(inputs[field], int):
                        new_seed = random.randint(1, 2**31 - 1)
                        inputs[field] = new_seed
                        applied.append(f"{node_id}.inputs.{field}={new_seed}")

    if patch_json_path:
        patch_data = json.loads(pathlib.Path(patch_json_path).read_text(encoding="utf-8"))
        if not isinstance(patch_data, dict):
            raise ValueError("--patch-json must contain a JSON object mapping node_id -> inputs dict")
        for node_id, fields in patch_data.items():
            if node_id not in wf:
                raise KeyError(f"Patch target node '{node_id}' not found in workflow")
            if isinstance(fields, dict):
                wf[node_id].setdefault("inputs", {})
                for k, v in fields.items():
                    wf[node_id]["inputs"][k] = v
                    applied.append(f"{node_id}.inputs.{k}={v!r}")

    for expr in set_overrides or []:
        if "=" not in expr:
            raise ValueError(f"Invalid --set expression (expected path=value): {expr}")
        lhs, rhs = expr.split("=", 1)
        parts = lhs.strip().split(".")
        if len(parts) < 2:
            raise ValueError(f"Invalid --set target path (expected node_id.inputs.field or node_id.field): {lhs}")
        node_id = parts[0]
        if node_id not in wf:
            raise KeyError(f"Node '{node_id}' not found in workflow")
        val = _parse_typed_value(rhs)
        if len(parts) == 2:
            wf[node_id].setdefault("inputs", {})[parts[1]] = val
            applied.append(f"{node_id}.inputs.{parts[1]}={val!r}")
        else:
            cur: Any = wf[node_id]
            for key in parts[1:-1]:
                if isinstance(cur, dict):
                    cur = cur.setdefault(key, {})
                else:
                    raise KeyError(f"Cannot traverse '{key}' in {lhs}")
            cur[parts[-1]] = val
            applied.append(f"{lhs}={val!r}")

    return wf, applied


def cmd_run_comfy(args: argparse.Namespace) -> Dict[str, Any]:
    comfy_url = args.comfy_url.rstrip("/")
    wf_path = pathlib.Path(args.workflow)
    raw = json.loads(wf_path.read_text(encoding="utf-8"))
    if _is_ui_workflow_format(raw):
        raise ValueError(
            "Workflow is in UI graph format, not API format. Export API format from ComfyUI before running."
        )

    patched_wf, applied = _apply_workflow_patches(
        raw,
        set_overrides=args.set,
        patch_json_path=args.patch_json,
        randomize_seeds=args.randomize_seeds,
    )

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        preview_path = out_dir / "patched_workflow.json"
        preview_path.write_text(json.dumps(patched_wf, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "status": "dry_run",
            "patched_workflow_path": str(preview_path),
            "applied_overrides": applied,
        }

    client_id = uuid.uuid4().hex
    submit_resp = _http_json(
        f"{comfy_url}/prompt",
        method="POST",
        payload={"prompt": patched_wf, "client_id": client_id},
        timeout=args.timeout,
    )
    prompt_id = submit_resp.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {submit_resp}")

    # Poll /history/{prompt_id}
    deadline = time.monotonic() + args.poll_timeout
    history_entry: Optional[Dict[str, Any]] = None
    while time.monotonic() < deadline:
        hist = _http_json(f"{comfy_url}/history/{prompt_id}", timeout=args.timeout)
        if isinstance(hist, dict) and prompt_id in hist:
            entry = hist[prompt_id]
            status_obj = entry.get("status", {})
            if status_obj.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution failed: {status_obj}")
            if entry.get("outputs") or status_obj.get("completed"):
                history_entry = entry
                break
        time.sleep(args.poll_interval)

    if history_entry is None:
        raise TimeoutError(f"Timed out waiting for ComfyUI prompt_id={prompt_id} after {args.poll_timeout}s")

    downloaded: List[Dict[str, Any]] = []
    outputs = history_entry.get("outputs", {})
    for node_id, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for media_key in ("images", "gifs", "videos", "audio"):
            items = node_out.get(media_key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                fname = item["filename"]
                subfolder = item.get("subfolder", "")
                ftype = item.get("type", "output")
                qs = urllib.parse.urlencode({"filename": fname, "subfolder": subfolder, "type": ftype})
                _, _, media_bytes = _http_request(f"{comfy_url}/view?{qs}", timeout=args.timeout)
                local_name = f"{node_id}_{fname}" if (out_dir / fname).exists() else fname
                local_path = out_dir / local_name
                local_path.write_bytes(media_bytes)
                downloaded.append(
                    {
                        "node_id": str(node_id),
                        "media_type": media_key,
                        "remote_filename": fname,
                        "local_path": str(local_path),
                        "bytes": len(media_bytes),
                    }
                )

    manifest = {
        "provider": "comfyui",
        "comfy_url": comfy_url,
        "prompt_id": prompt_id,
        "workflow": str(wf_path),
        "applied_overrides": applied,
        "outputs": downloaded,
    }
    (out_dir / "gen_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def cmd_run_cloud(args: argparse.Namespace) -> Dict[str, Any]:
    headers: Dict[str, str] = {}
    if args.auth_env:
        token = os.environ.get(args.auth_env)
        if not token:
            raise EnvironmentError(f"Environment variable '{args.auth_env}' is not set")
        prefix = args.auth_prefix
        headers[args.auth_header] = f"{prefix}{token}" if prefix else token

    for h in args.header or []:
        if ":" not in h:
            raise ValueError(f"Invalid --header (expected Key: Value): {h}")
        k, v = h.split(":", 1)
        headers[k.strip()] = v.strip()

    body_payload: Optional[Any] = None
    if args.body_file:
        body_payload = json.loads(pathlib.Path(args.body_file).read_text(encoding="utf-8"))
    elif args.body_json:
        body_payload = json.loads(args.body_json)

    resp = _http_json(
        args.url,
        method=args.method,
        headers=headers,
        payload=body_payload,
        timeout=args.timeout,
    )

    final_resp = resp
    if args.poll_url_template:
        job_id = _get_dot_path(resp, args.job_id_path) if args.job_id_path else resp.get("id")
        if job_id is None:
            raise RuntimeError(f"Could not extract job_id using path '{args.job_id_path}' from response: {resp}")
        poll_url = args.poll_url_template.replace("{id}", str(job_id))
        done_values = {s.strip().lower() for s in args.done_status.split(",") if s.strip()}
        fail_values = {s.strip().lower() for s in args.fail_status.split(",") if s.strip()}
        deadline = time.monotonic() + args.poll_timeout
        final_resp = None
        while time.monotonic() < deadline:
            polled = _http_json(poll_url, method="GET", headers=headers, timeout=args.timeout)
            st = str(_get_dot_path(polled, args.status_path) or "").lower()
            if st in fail_values:
                raise RuntimeError(f"Cloud job {job_id} failed with status='{st}': {polled}")
            if st in done_values:
                final_resp = polled
                break
            time.sleep(args.poll_interval)
        if final_resp is None:
            raise TimeoutError(f"Timed out polling cloud job {job_id} after {args.poll_timeout}s")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[Dict[str, Any]] = []

    if args.result_url_path:
        extracted = _get_dot_path(final_resp, args.result_url_path)
        urls = extracted if isinstance(extracted, list) else ([extracted] if extracted else [])
        for idx, u in enumerate(urls):
            if not isinstance(u, str):
                continue
            _, _, blob = _http_request(u, timeout=args.timeout)
            parsed = urllib.parse.urlparse(u)
            fname = pathlib.Path(parsed.path).name or f"cloud_output_{idx}.bin"
            local_path = out_dir / fname
            local_path.write_bytes(blob)
            downloaded.append({"source_url": u, "local_path": str(local_path), "bytes": len(blob)})
    elif args.result_b64_path:
        extracted = _get_dot_path(final_resp, args.result_b64_path)
        items = extracted if isinstance(extracted, list) else ([extracted] if extracted else [])
        for idx, b64 in enumerate(items):
            if not isinstance(b64, str):
                continue
            raw_bytes = base64.b64decode(b64.split(",", 1)[-1])
            local_path = out_dir / f"cloud_output_{idx}{args.b64_ext}"
            local_path.write_bytes(raw_bytes)
            downloaded.append({"local_path": str(local_path), "bytes": len(raw_bytes)})

    manifest = {
        "provider": "cloud_http",
        "submit_url": args.url,
        "outputs": downloaded,
        "response_keys": sorted(final_resp.keys()) if isinstance(final_resp, dict) else [],
    }
    (out_dir / "gen_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def cmd_self_test(_args: argparse.Namespace) -> Dict[str, Any]:
    """Spin up an in-process mock ComfyUI + Cloud HTTP server and verify all primitives."""
    # Minimal valid 1x1 PNG bytes
    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
    )
    state: Dict[str, Any] = {"uploaded": [], "prompts": {}, "cloud_polls": 0}

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/object_info":
                self._send_json(
                    200,
                    {
                        "CheckpointLoaderSimple": {
                            "input": {"required": {"ckpt_name": [["ill_v2.safetensors", "anima_v1.safetensors"]]}}
                        },
                        "UNETLoader": {
                            "input": {"required": {"unet_name": [["moss_image_sft.safetensors"]]}}
                        },
                        "BiRefNetRMBG": {"input": {"required": {}}},
                        "MiniMaxH3FirstLastFrame": {"input": {"required": {}}},
                        "MOSSLayoutBoundingBoxes": {"input": {"required": {}}},
                    },
                )
            elif parsed.path.startswith("/history/"):
                pid = parsed.path.split("/history/", 1)[1]
                self._send_json(
                    200,
                    {
                        pid: {
                            "status": {"completed": True, "status_str": "success"},
                            "outputs": {
                                "9": {
                                    "images": [
                                        {"filename": "mock_out.png", "subfolder": "", "type": "output"}
                                    ]
                                }
                            },
                        }
                    },
                )
            elif parsed.path == "/view":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(tiny_png)))
                self.end_headers()
                self.wfile.write(tiny_png)
            elif parsed.path == "/v1/jobs/job_42":
                state["cloud_polls"] += 1
                status = "succeeded" if state["cloud_polls"] >= 2 else "running"
                port = self.server.server_address[1]
                self._send_json(
                    200,
                    {
                        "id": "job_42",
                        "status": status,
                        "result": {"urls": [f"http://127.0.0.1:{port}/download/cloud_img.png"]},
                    },
                )
            elif parsed.path == "/download/cloud_img.png":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(tiny_png)))
                self.end_headers()
                self.wfile.write(tiny_png)
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path == "/upload/image":
                state["uploaded"].append(len(body))
                self._send_json(200, {"name": "ref_input.png", "subfolder": "", "type": "input"})
            elif self.path == "/prompt":
                payload = json.loads(body.decode("utf-8"))
                pid = "prompt_test_001"
                state["prompts"][pid] = payload
                self._send_json(200, {"prompt_id": pid})
            elif self.path == "/v1/jobs":
                assert self.headers.get("Authorization") == "Bearer mock-secret-token"
                self._send_json(200, {"job": {"id": "job_42"}, "status": "queued"})
            else:
                self._send_json(404, {"error": f"Unknown POST {self.path}"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            wf_dir = tmp_path / "workflows"
            wf_dir.mkdir()
            sample_wf = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ill_v2.safetensors"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "smiling anime girl", "clip": ["1", 1]}},
                "3": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 20, "cfg": 5.5, "model": ["1", 0]}},
                "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "out", "images": ["3", 0]}},
            }
            wf_file = wf_dir / "sample_api.json"
            wf_file.write_text(json.dumps(sample_wf), encoding="utf-8")
            (wf_dir / "catalog.json").write_text(
                json.dumps({"expression_swap": {"workflow": "sample_api.json"}}), encoding="utf-8"
            )

            ref_file = tmp_path / "ref.png"
            ref_file.write_bytes(tiny_png)

            # 1. Discover
            os.environ["MOCK_CLOUD_API_KEY"] = "mock-secret-token"
            disc = cmd_discover(
                argparse.Namespace(comfy_url=base_url, workflows_dir=str(wf_dir), timeout=5.0)
            )
            assert disc["comfyui"]["reachable"] is True
            assert "ill_v2.safetensors" in disc["comfyui"]["models"]["checkpoints"]
            assert "BiRefNetRMBG" in disc["comfyui"]["capability_nodes"]["matting_or_alpha"]
            assert disc["workflow_catalog"]["expression_swap"]["workflow"] == "sample_api.json"
            assert "MOCK_CLOUD_API_KEY" in disc["configured_cloud_env_vars"]
            assert "mock-secret-token" not in json.dumps(disc)

            # 2. Inspect
            insp = cmd_inspect(argparse.Namespace(workflow=str(wf_file)))
            assert insp["api_ready"] is True and insp["node_count"] == 4

            # 3. Upload
            up = cmd_upload(
                argparse.Namespace(
                    comfy_url=base_url, file=str(ref_file), subfolder="", type="input", overwrite=True, timeout=5.0
                )
            )
            assert up["comfyui_response"]["name"] == "ref_input.png"

            # 4. Run ComfyUI with dynamic --set overrides & seed randomization
            out_comfy = tmp_path / "out_comfy"
            res_comfy = cmd_run_comfy(
                argparse.Namespace(
                    comfy_url=base_url,
                    workflow=str(wf_file),
                    output_dir=str(out_comfy),
                    set=["2.inputs.text=happy expression", "3.inputs.steps=28"],
                    patch_json=None,
                    randomize_seeds=True,
                    dry_run=False,
                    timeout=5.0,
                    poll_timeout=10.0,
                    poll_interval=0.05,
                )
            )
            assert len(res_comfy["outputs"]) == 1
            assert pathlib.Path(res_comfy["outputs"][0]["local_path"]).is_file()
            sent_prompt = state["prompts"]["prompt_test_001"]["prompt"]
            assert sent_prompt["2"]["inputs"]["text"] == "happy expression"
            assert sent_prompt["3"]["inputs"]["steps"] == 28

            # 5. Run generic async cloud API
            out_cloud = tmp_path / "out_cloud"
            res_cloud = cmd_run_cloud(
                argparse.Namespace(
                    url=f"{base_url}/v1/jobs",
                    method="POST",
                    auth_env="MOCK_CLOUD_API_KEY",
                    auth_header="Authorization",
                    auth_prefix="Bearer ",
                    header=[],
                    body_json='{"prompt": "sunset rooftop"}',
                    body_file=None,
                    poll_url_template=f"{base_url}/v1/jobs/{{id}}",
                    job_id_path="job.id",
                    status_path="status",
                    done_status="succeeded,completed",
                    fail_status="failed,error",
                    result_url_path="result.urls",
                    result_b64_path=None,
                    b64_ext=".png",
                    output_dir=str(out_cloud),
                    timeout=5.0,
                    poll_timeout=10.0,
                    poll_interval=0.05,
                )
            )
            assert len(res_cloud["outputs"]) == 1
            assert pathlib.Path(res_cloud["outputs"][0]["local_path"]).is_file()
    finally:
        os.environ.pop("MOCK_CLOUD_API_KEY", None)
        server.shutdown()
        server.server_close()

    return {
        "status": "PASS",
        "message": "SELF-TEST PASSED",
        "checks": ["discover", "inspect", "upload", "run-comfy", "run-cloud"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Agent-native ComfyUI + Cloud generation bridge (thin primitives, zero hardcoding)."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Probe local ComfyUI models/nodes, workflows dir, and cloud env vars.")
    p_disc.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    p_disc.add_argument("--workflows-dir", default="")
    p_disc.add_argument("--timeout", type=float, default=10.0)

    p_insp = sub.add_parser("inspect", help="Summarize a ComfyUI workflow JSON for agent editing.")
    p_insp.add_argument("workflow")

    p_up = sub.add_parser("upload", help="Upload an image/mask/media file to ComfyUI /upload/image.")
    p_up.add_argument("file")
    p_up.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    p_up.add_argument("--subfolder", default="")
    p_up.add_argument("--type", default="input")
    p_up.add_argument("--overwrite", action="store_true", default=True)
    p_up.add_argument("--timeout", type=float, default=30.0)

    p_run = sub.add_parser("run-comfy", help="Patch and run any ComfyUI API workflow JSON, then download outputs.")
    p_run.add_argument("workflow")
    p_run.add_argument("--output-dir", required=True)
    p_run.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    p_run.add_argument("--set", action="append", default=[], help="Override node input: node_id.inputs.field=value")
    p_run.add_argument("--patch-json", default=None, help="JSON file mapping node_id -> {field: value}")
    p_run.add_argument("--randomize-seeds", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--timeout", type=float, default=30.0)
    p_run.add_argument("--poll-timeout", type=float, default=600.0)
    p_run.add_argument("--poll-interval", type=float, default=1.0)

    p_cloud = sub.add_parser("run-cloud", help="Submit & optionally poll any cloud generation REST endpoint.")
    p_cloud.add_argument("--url", required=True)
    p_cloud.add_argument("--output-dir", required=True)
    p_cloud.add_argument("--method", default="POST")
    p_cloud.add_argument("--auth-env", default=None, help="Env var holding API key (never logged)")
    p_cloud.add_argument("--auth-header", default="Authorization")
    p_cloud.add_argument("--auth-prefix", default="Bearer ")
    p_cloud.add_argument("--header", action="append", default=[])
    p_cloud.add_argument("--body-json", default=None)
    p_cloud.add_argument("--body-file", default=None)
    p_cloud.add_argument("--poll-url-template", default=None, help="e.g. https://api.example.com/jobs/{id}")
    p_cloud.add_argument("--job-id-path", default="id")
    p_cloud.add_argument("--status-path", default="status")
    p_cloud.add_argument("--done-status", default="succeeded,completed,done,success")
    p_cloud.add_argument("--fail-status", default="failed,error,canceled,cancelled")
    p_cloud.add_argument("--result-url-path", default=None)
    p_cloud.add_argument("--result-b64-path", default=None)
    p_cloud.add_argument("--b64-ext", default=".png")
    p_cloud.add_argument("--timeout", type=float, default=60.0)
    p_cloud.add_argument("--poll-timeout", type=float, default=600.0)
    p_cloud.add_argument("--poll-interval", type=float, default=2.0)

    sub.add_parser("self-test", help="Run in-process mock HTTP server self-test for all primitives.")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    handlers = {
        "discover": cmd_discover,
        "inspect": cmd_inspect,
        "upload": cmd_upload,
        "run-comfy": cmd_run_comfy,
        "run-cloud": cmd_run_cloud,
        "self-test": cmd_self_test,
    }
    try:
        result = handlers[args.command](args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
