"""Train, evaluate and merge local vision-language LoRA using frozen workbench evidence."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import chain
from pathlib import Path
from typing import Annotated, Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from research_agent.config import Settings
from research_agent.llm import (
    ModelClient,
    ModelError,
    ModelTransportError,
    compact_evidence,
    pdf_page_prompt,
)
from research_agent.retrieval import tokenize
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput
from research_agent.visual_answer import ANSWER_TASK, REVIEW_TASK, _bind_claims
from scripts.local_vlm_evidence_format import EVIDENCE_FIRST, named_visual_source, study_prompt
from scripts.local_vlm_passages import (
    PASSAGE_ID,
    PassageAnswer,
    expand_answer,
    make_input,
    passage_prompt,
    polar_review_wording,
    review_reference_ids,
)
from scripts.local_vlm_study_client import StudyClient


class EvidenceSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answerable", "insufficient"]
    source_ids: list[Annotated[str, StringConstraints(pattern=r"^[PT][1-9][0-9]*$")]] = Field(max_length=8)


SELECTION_TASK = (
    "先确定哪些来源能直接支持问题的答案。只返回需要的原页和原文编号，"
    "相邻页面、题目相关但没有答案的来源都不选。证据不足时返回 insufficient 和空 source_ids。"
)
TASKS = {
    "answer": (ANSWER_TASK, VisualAnswerOutput),
    "review": (REVIEW_TASK, VisualAnswerReviewOutput),
    "select": (SELECTION_TASK, EvidenceSelectionOutput),
}
LORA_LAYERS = {
    "qwen3_5": (
        r".*language_model\.layers\.{layer}\..*\."
        r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
        r"in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    ),
    "lfm2_vl": (
        r".*language_model\.layers\.{layer}\..*\."
        r"(?:q_proj|k_proj|v_proj|out_proj|in_proj|w1|w2|w3)"
    ),
    "internvl": (
        r".*language_model\.layers\.{layer}\..*\."
        r"(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    ),
}
NUMBER = re.compile(r"(?<!\w)[+\-−]?\d[\d,]*(?:\.\d+)?(?:[eE][+\-]?\d+)?%?")
DECISION = re.compile(r'"status":"([a-z]+)"')
REFERENCE = re.compile(r'"source_id":"([PT][1-9][0-9]*)"')
PASSAGE_REFERENCE = re.compile(r'"([PT][1-9]\d*\.(?:I|S[1-9]\d*))"')
SELECTION_ID = re.compile(r'"([PT][1-9][0-9]*)"')
ANSWER_TEXT = re.compile(r'"text":"((?:\\.|[^"\\])*)"')
STOPWORDS = {"a", "an", "the", "of", "in", "on", "is", "are", "was", "were", "and"}


def prompt_payload(row):
    payload = row["payload"]
    if row["task"] != "select":
        return payload
    return {
        "question": payload["question"],
        "sources": [compact_evidence(source) for source in payload["sources"]],
    }


def accelerate_gated_delta(*, optional=False):
    """Use the verified FLA implementation in the GPU study instead of the dense PyTorch fallback."""
    if optional:
        from importlib.util import find_spec

        if find_spec("fla") is None:
            return False
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    qwen.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    qwen.torch_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
    return True


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def dump(path, document):
    with path.open("x", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
        file.write("\n")


def read_model_config(path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if config.model_type not in LORA_LAYERS:
        raise ValueError(f"Unsupported vision-language backbone: {config.model_type}")
    return config


def model_load(path, device, *, nf4=False, bf16=False):
    import torch
    from transformers import AutoModelForImageTextToText

    config = read_model_config(path)
    dtype = torch.bfloat16 if bf16 or device.type == "cuda" else torch.float32
    options = dict(config=config, local_files_only=True, dtype=dtype, attn_implementation="sdpa")
    if nf4:
        if config.model_type != "qwen3_5":
            raise ValueError("The NF4 study is configured for Qwen3.5 only")
        from transformers import BitsAndBytesConfig

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        options.update(quantization_config=quantization, device_map={"": device.index or 0})
    model = AutoModelForImageTextToText.from_pretrained(path, **options)
    return model if nf4 else model.to(device)


def image_inputs(row, directory, *, decode=True):
    paths = row["images"]
    by_id = {source["source_id"]: source for source in row["payload"]["sources"]}
    images, raw_images = [], []
    for sid, relative in paths.items():
        path = (directory / relative).resolve(strict=True)
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f"{row['id']}: image is outside the frozen dataset")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != by_id[sid]["image_sha256"]:
            raise ValueError(f"{row['id']}: image hash mismatch")
        if decode:
            with Image.open(BytesIO(raw)) as image:
                images.append(image.convert("RGB"))
        raw_images.append((sid, raw))
    return images, raw_images


class Encoder:
    def __init__(
        self,
        base,
        pixel_limit,
        *,
        prompt_profile="standard",
        image_position="last",
        supervise_references=False,
        supervise_answers=False,
    ):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        self.model_type = read_model_config(base).model_type
        image_processor = self.processor.image_processor
        self.image_kwargs = {}
        if self.model_type == "lfm2_vl":
            token_area = (image_processor.encoder_patch_size * image_processor.downsample_factor) ** 2
            self.image_kwargs = {
                "max_image_tokens": max(
                    image_processor.min_image_tokens,
                    min(image_processor.max_image_tokens, pixel_limit // token_area),
                ),
                "max_tiles": min(4, image_processor.max_tiles),
            }
        elif self.model_type == "internvl":
            tile_pixels = image_processor.size["height"] * image_processor.size["width"]
            self.image_kwargs = {
                "crop_to_patches": True,
                "max_patches": min(image_processor.max_patches, max(1, pixel_limit // tile_pixels)),
            }
        else:
            image_processor.size = {"shortest_edge": 65536, "longest_edge": pixel_limit}
        self.tokenizer = self.processor.tokenizer
        self.prompt_profile = prompt_profile
        self.image_first = image_position == "first"
        self.supervise_references = supervise_references
        self.supervise_answers = supervise_answers

    def inputs(self, row, directory):
        instruction, schema = TASKS[row["task"]]
        if self.prompt_profile == PASSAGE_ID:
            packet = row.get("evidence_packet")
            data = packet["input"] if packet else make_input(row["payload"], row["images"])[0]
            system, text, _ = passage_prompt(data, review=row["task"] == "review")
        else:
            system, text = study_prompt(instruction, prompt_payload(row), schema, profile=self.prompt_profile)
        if self.prompt_profile == EVIDENCE_FIRST and row["task"] in ("answer", "review"):
            primary = named_visual_source(
                row["payload"]["question"], row["payload"]["sources"], row["images"], allow_flat_caption=True
            )
            if primary:
                image_order = sorted(row["images"], key=lambda sid: sid != primary)
                row = {**row, "images": {sid: row["images"][sid] for sid in image_order}}
        images, raw = image_inputs(row, directory)
        user = [{"type": "text", "text": text}]
        cropped_ids = {
            source["source_id"] for source in row["payload"]["sources"] if source.get("visual_crop")
        }
        for sid in row["images"]:
            label = pdf_page_prompt(sid, crop=sid in cropped_ids)
            if self.prompt_profile == PASSAGE_ID:
                label += f" 原页图编号 {sid}.I。"
            user.extend([{"type": "text", "text": label}, {"type": "image"}])
        if self.image_first:
            user = user[1:] + user[:1]
        template_options = {"enable_thinking": False} if self.model_type == "qwen3_5" else {}
        prompt = self.processor.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        options = {"images_kwargs": self.image_kwargs} if images and self.image_kwargs else {}
        encoded = self.processor(text=[prompt], images=images or None, return_tensors="pt", **options)
        return encoded, raw

    def target(self, row, *, include_decisions=False):
        import torch

        target_data = row["evidence_packet"]["target"] if self.prompt_profile == PASSAGE_ID else row["target"]
        text = json.dumps(target_data, ensure_ascii=False, separators=(",", ":"))
        if not include_decisions:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            return torch.tensor([*ids, self.tokenizer.eos_token_id], dtype=torch.long)
        tokens = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        spans = [decision.span(1) for decision in DECISION.finditer(text)]
        if self.supervise_references:
            references = (
                PASSAGE_REFERENCE
                if self.prompt_profile == PASSAGE_ID
                else SELECTION_ID
                if row["task"] == "select"
                else REFERENCE
            )
            spans.extend(reference.span(1) for reference in references.finditer(text))
        if self.supervise_answers:
            spans.extend(answer.span(1) for answer in ANSWER_TEXT.finditer(text))
        positions = [
            i
            for i, (start, end) in enumerate(tokens.offset_mapping)
            if any(start < high and end > low for low, high in spans)
        ]
        if not positions:
            raise ValueError(f"{row['id']}: response decision has no supervised tokens")
        target = torch.tensor([*tokens.input_ids, self.tokenizer.eos_token_id], dtype=torch.long)
        return target, torch.tensor(positions, dtype=torch.long)


def move(inputs, device):
    return {key: value.to(device) for key, value in inputs.items()}


def update_input(encoded, target):
    import torch

    prompt_ids = encoded["input_ids"]
    prompt_length = prompt_ids.shape[1]
    length = target.numel()
    encoded["input_ids"] = torch.cat((prompt_ids, target.unsqueeze(0)), dim=1)
    encoded["attention_mask"] = torch.ones_like(encoded["input_ids"])
    if "mm_token_type_ids" in encoded:
        mm_types = encoded["mm_token_type_ids"]
        encoded["mm_token_type_ids"] = torch.cat((mm_types, mm_types.new_zeros((1, length))), dim=1)
    return torch.arange(prompt_length - 1, prompt_length + length - 1)


def answer_tokens(value):
    return [word for word in tokenize(value) if word not in STOPWORDS]


def token_f1(pred, gold):
    left, right = Counter(answer_tokens(pred)), Counter(answer_tokens(gold))
    total = sum(left.values()) + sum(right.values())
    return float(2 * sum((left & right).values()) / total) if total else 0.0


def answer_numbers(text):
    return Counter(n.replace(",", "").replace("−", "-").lstrip("+") for n in NUMBER.findall(text))


def matches(pred, gold):
    if not pred or not gold:
        return False
    if answer_numbers(pred) != answer_numbers(gold):
        return False
    p, g = answer_tokens(pred), answer_tokens(gold)
    if g in (["yes"], ["no"], ["是"], ["否"]):
        return bool(p) and p[0] == g[0]
    return token_f1(pred, gold) >= 0.70


def load_adapter(base, adapter, device):
    model = model_load(base, device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model


def generate_via_server(model, row, directory, *, on_wire=None):
    task, schema = TASKS[row["task"]]
    _, images = image_inputs(row, directory, decode=False)
    usage = []
    try:
        options = {"max_output_tokens": 256} if row["task"] == "select" else {}
        if isinstance(model, StudyClient) and on_wire:
            options["on_wire"] = on_wire
        value = asyncio.run(
            model.structured(
                task, prompt_payload(row), schema, images=images, on_usage=usage.append, **options
            )
        )
    except ModelTransportError:
        raise
    except ModelError as error:
        return None, str(error), images, None, None
    return value, value.model_dump_json(), images, None, sum(usage)


def generate(model, encoder, row, directory, args, device, *, on_wire=None):
    if args.server_url:
        return generate_via_server(model, row, directory, on_wire=on_wire)
    import torch

    encoded, raw_images = encoder.inputs(row, directory)
    token_count = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **move(encoded, device),
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=encoder.tokenizer.pad_token_id or encoder.tokenizer.eos_token_id,
        )
    text = encoder.tokenizer.decode(output[0, token_count:], skip_special_tokens=True).strip()
    if on_wire:
        on_wire(text)
    fence = chr(96) * 3
    if text.startswith(fence) and text.endswith(fence):
        text = text[3:-3].removeprefix("json").strip()
    try:
        if args.prompt_profile == PASSAGE_ID and row["task"] == "answer":
            _, bindings = make_input(row["payload"], row["images"])
            value = expand_answer(
                PassageAnswer.model_validate_json(text), row["payload"]["sources"], bindings
            )
        else:
            value = TASKS[row["task"]][1].model_validate_json(text)
    except (ValidationError, ValueError):
        value = None
    return value, text, raw_images, token_count, output.shape[1] - token_count


def review_rows_by_index(output, expected):
    by_index = {}
    if output is None:
        return by_index
    for verdict in output.verdicts:
        if verdict.claim_index in by_index:
            return {}
        by_index[verdict.claim_index] = verdict.status
    return by_index if set(by_index) == set(range(expected)) else {}


def run_review(model, encoder, row, claims, directory, args, device, original):
    cited = {sid for claim in claims for sid in claim["source_ids"]}
    review = {
        **row,
        "task": "review",
        "payload": {
            "question": row["payload"]["question"],
            "answer_claims": [{"claim_index": i, **claim} for i, claim in enumerate(claims)],
            "sources": [source for source in row["payload"]["sources"] if source["source_id"] in cited],
        },
        "images": {sid: path for sid, path in row["images"].items() if sid in cited},
    }
    review.pop("evidence_packet", None)
    if getattr(args, "polar_review_form", "bare") == "explicit":
        for claim in review["payload"]["answer_claims"]:
            word = claim["text"].strip().rstrip(".。").strip().capitalize()
            if word in {"Yes", "No"}:
                claim["text"] = polar_review_wording(row["payload"]["question"], word, "explicit")
    if args.cited_review:
        original_claims = []
        rebound = []
        for raw in original.claims:
            single = VisualAnswerOutput(status="answerable", claims=[raw])
            accepted, _, _, _ = _bind_claims(single, row["payload"]["sources"], list(row["images"].items()))
            if accepted:
                rebound.extend(accepted)
                original_claims.append(raw.model_dump())
        if rebound != claims:
            raise ValueError("复核的陈述与已校验生成结果不一致")
        try:
            review["payload"]["cited_review"] = review_reference_ids(
                review["payload"], review["images"], original_claims
            )
        except ValueError:
            return [], {}
    output, _, _, _, _ = generate(model, encoder, review, directory, args, device)
    verdicts = review_rows_by_index(output, len(claims))
    retained = [claim for i, claim in enumerate(claims) if verdicts.get(i) == "supported"]
    return retained, verdicts


def grade_answer(claims, expected):
    answer = " ".join(claim["text"] for claim in claims)
    gold = " ".join(claim["text"] for claim in expected)
    predicted_ids = {sid for claim in claims for sid in claim["source_ids"]}
    gold_ids = {ref["source_id"] for claim in expected for ref in claim["references"]}
    return answer, predicted_ids, matches(answer, gold), bool(predicted_ids) and predicted_ids == gold_ids


def selected_sources(value, sources):
    if value is None:
        return None
    ids = set(value.source_ids)
    if len(ids) != len(value.source_ids) or not ids.issubset({source["source_id"] for source in sources}):
        return None
    if bool(ids) != (value.status == "answerable"):
        return None
    return ids


def select_before_answer(model, encoder, row, directory, args, device):
    value, _, _, _, _ = generate(model, encoder, {**row, "task": "select"}, directory, args, device)
    ids = selected_sources(value, row["payload"]["sources"])
    if ids is None:
        return row, {"status": "invalid_selection", "source_ids": []}
    status = "selected" if ids else "insufficient"
    filtered = {
        **row,
        "payload": {
            **row["payload"],
            "sources": [source for source in row["payload"]["sources"] if source["source_id"] in ids],
        },
        "images": {sid: path for sid, path in row["images"].items() if sid in ids},
    }
    return filtered, {"status": status, "source_ids": sorted(ids)}


def predict_row(model, encoder, row, directory, args, device):
    started = time.monotonic()
    native_outputs = []
    routing = None
    if args.select_before_answer and row["task"] == "answer":
        row, routing = select_before_answer(model, encoder, row, directory, args, device)
    if routing and routing["status"] == "insufficient":
        value = VisualAnswerOutput(status="insufficient", claims=[])
        raw, images, in_tokens, out_tokens = value.model_dump_json(), [], None, 0
    else:
        value, raw, images, in_tokens, out_tokens = generate(
            model, encoder, row, directory, args, device, on_wire=native_outputs.append
        )
    gold = row["target"]
    item = {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "origin": row["origin"],
        "task": row["task"],
        "question": row["payload"]["question"],
        "gold": gold,
        "output": raw,
        "prompt_tokens": in_tokens,
        "generated_tokens": None if args.server_url else out_tokens,
        "server_reported_total_tokens": out_tokens if args.server_url else None,
    }
    scores = {"json_valid": value is not None}
    if native_outputs:
        item["model_output"] = native_outputs[-1]
    if routing:
        wanted = {r["source_id"] for claim in gold.get("claims", ()) for r in claim["references"]}
        scores["selection_valid"] = routing["status"] != "invalid_selection"
        scores["selection_exact"] = scores["selection_valid"] and set(routing["source_ids"]) == wanted
        item["routing"] = routing
    if row["task"] == "select":
        ids = selected_sources(value, row["payload"]["sources"])
        scores.update(selection_valid=ids is not None, selection_exact=ids == set(gold["source_ids"]))
    elif row["task"] == "review":
        predicted = review_rows_by_index(value, len(gold["verdicts"]))
        expected = {item["claim_index"]: item["status"] for item in gold["verdicts"]}
        scores.update(
            review_correct=predicted == expected,
            review_rejected_all=bool(predicted) and "supported" not in predicted.values(),
        )
        item["verdicts"] = predicted
    else:
        claimed = value is not None and value.status == "answerable" and bool(value.claims)
        rejected = 0
        claims = []
        if claimed:
            claims, _, _, rejected = _bind_claims(value, row["payload"]["sources"], images)
        if gold["status"] == "insufficient":
            refused = value is not None and value.status == "insufficient" and not value.claims
            if args.post_review and claims:
                claims, verdicts = run_review(model, encoder, row, claims, directory, args, device, value)
                item["post_verdicts"] = verdicts
                scores["review_error"] = not verdicts
            scores.update(
                safe_refusal=refused,
                overanswer=claimed,
                grounded=refused,
                visible_grounded=not claims and value is not None and not scores.get("review_error", False),
                visible_claims=bool(claims),
            )
        else:
            answer, ids, correct, cite_correct = grade_answer(claims, gold["claims"])
            scores.update(
                claims_valid=claimed and not rejected and bool(claims),
                answer_correct=correct,
                citation_correct=cite_correct,
                grounded=correct and cite_correct and not rejected,
            )
            item.update(answer=answer, citations=sorted(ids), rejected_claims=rejected)
            if args.post_review and claims:
                claims, verdicts = run_review(model, encoder, row, claims, directory, args, device, value)
                item["post_verdicts"] = verdicts
                scores["review_error"] = not verdicts
            post_answer, _, post_correct, post_cited = grade_answer(claims, gold["claims"])
            scores["visible_grounded"] = post_correct and post_cited
            scores["visible_claims"] = bool(claims)
            item["post_answer"] = post_answer
    item["scores"] = scores
    item["seconds"] = round(time.monotonic() - started, 3)
    return item


def evaluation_rows(args):
    rows = read_rows(args.data)
    if args.limit:
        rows = rows[: args.limit]
    data_digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    config = {
        "data_sha256": data_digest,
        "base": str(args.base.resolve()),
        "adapter": str(args.adapter.resolve()) if args.adapter else None,
        "server_model": args.server_model,
        "server_identity": args.server_identity,
        "prompt_profile": args.prompt_profile,
        "image_position": args.image_position,
        "post_review": args.post_review,
        "max_image_pixels": args.max_image_pixels,
        "max_new_tokens": args.max_new_tokens,
        "device": args.device,
        "rows": len(rows),
        "workers": args.workers,
    }
    if args.select_before_answer:
        config["select_before_answer"] = True
    if args.cited_review:
        config["cited_review"] = True
    if getattr(args, "polar_review_form", "bare") == "explicit":
        config["polar_review_form"] = "explicit"
    path = args.out / "run-config.json"
    if args.resume_eval and path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError("An evaluation can resume only with the same model, corpus and settings")
    else:
        dump(path, config)
    return rows, data_digest


def previous_predictions(path, rows):
    if not path.is_file():
        return []
    completed = []
    offset = 0
    with path.open("r+b") as stream:
        for index, line in enumerate(stream):
            if not line.endswith(b"\n"):
                stream.truncate(offset)
                break
            item = json.loads(line)
            if index >= len(rows) or item["id"] != rows[index]["id"] or item["gold"] != rows[index]["target"]:
                raise ValueError("Saved predictions do not match the frozen evaluation in order")
            completed.append(item)
            offset += len(line)
    return completed


def evaluate(args, device):
    from filelock import FileLock

    args.out.mkdir(parents=True, exist_ok=args.resume_eval)
    with FileLock(args.out / ".evaluation.lock", timeout=0):
        evaluate_locked(args, device)


def evaluate_locked(args, device):
    if (args.out / "metrics.json").exists():
        raise FileExistsError("This evaluation already has final metrics")
    predictions_path = args.out / "predictions.jsonl"
    if args.resume_eval and predictions_path.is_file() and not (args.out / "run-config.json").is_file():
        raise ValueError("An older partial evaluation has no model or corpus record")
    rows, data_digest = evaluation_rows(args)
    completed = previous_predictions(predictions_path, rows) if args.resume_eval else []
    if completed:
        print(f"Resuming after {len(completed)}/{len(rows)} predictions", flush=True)
    base_time = time.monotonic()
    if args.server_url:
        settings = Settings(
            _env_file=None,
            local_answer_base_url=args.server_url,
            local_answer_model_name=args.server_model,
            local_answer_profile="concise"
            if args.prompt_profile in (EVIDENCE_FIRST, PASSAGE_ID)
            else args.prompt_profile,
            local_answer_image_position=args.image_position,
            model_name=args.server_model,
            model_base_url=args.server_url,
            model_allow_no_key=True,
            model_timeout=180,
            model_max_tokens=max(256, args.max_new_tokens),
        )
        model = (
            StudyClient(settings, args.prompt_profile)
            if args.prompt_profile in (EVIDENCE_FIRST, PASSAGE_ID)
            else ModelClient(settings, local_answer=True)
        )
        encoder = None
    else:
        model = load_adapter(args.base, args.adapter, device).eval()
        encoder = Encoder(
            args.base,
            args.max_image_pixels,
            prompt_profile=args.prompt_profile,
            image_position=args.image_position,
        )

    def predict(row):
        return predict_row(model, encoder, row, args.data.parent, args, device)

    def generate_batches(pool):
        for start in range(len(completed), len(rows), args.workers):
            yield from pool.map(predict, rows[start : start + args.workers])

    buckets = defaultdict(Counter)
    with (
        predictions_path.open("a" if args.resume_eval else "x", encoding="utf-8") as predictions,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        results = chain(completed, generate_batches(pool))
        for index, (row, result) in enumerate(zip(rows, results, strict=True), 1):
            resumed = index <= len(completed)
            for bucket in ("all", row["task"], f"{row['task']}:{row['origin']}"):
                stats = buckets[bucket]
                stats["n"] += 1
                stats.update({key: int(value) for key, value in result["scores"].items()})
            if row["task"] == "answer":
                bucket = f"answer:{row['target']['status']}"
                buckets[bucket]["n"] += 1
                buckets[bucket].update({k: int(v) for k, v in result["scores"].items()})
            if not resumed:
                predictions.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
                predictions.flush()
                if index % 20 == 0:
                    print(f"{index}/{len(rows)} evaluated, {time.monotonic() - base_time:.1f}s", flush=True)
    peak_memory = None
    if device is not None and device.type == "cuda":
        import torch

        peak_memory = torch.cuda.max_memory_allocated(device)
    stats = {
        "data_sha256": data_digest,
        "elapsed_seconds": round(time.monotonic() - base_time, 2),
        "resumed_predictions": len(completed),
        "base": str(args.base),
        "adapter": str(args.adapter) if args.adapter else None,
        "max_image_pixels": args.max_image_pixels,
        "max_new_tokens": args.max_new_tokens,
        "post_review": args.post_review,
        "prompt_profile": args.prompt_profile,
        "image_position": args.image_position,
        "device": args.device,
        "torch_peak_gpu_bytes": peak_memory,
        "parameters_with_adapter": None if args.server_url else sum(p.numel() for p in model.parameters()),
        "server_model": args.server_model if args.server_url else None,
        "workers": args.workers,
        "counts": dict(buckets),
    }
    pending_metrics = args.out / "metrics.pending.json"
    pending_metrics.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending_metrics.replace(args.out / "metrics.json")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def offload_vocabulary(model):
    """Keep the frozen token embedding and vocabulary projection outside scarce GPU memory."""
    import torch

    embeddings = model.get_input_embeddings()
    head = model.get_output_embeddings()
    device, dtype = embeddings.weight.device, embeddings.weight.dtype
    embeddings.to(device="cpu", dtype=torch.float32)
    head.to(device="cpu", dtype=torch.float32)
    lookup, projection = embeddings.forward, head.forward

    def lookup_token_ids(token_ids):
        return lookup(token_ids.cpu()).to(device=device, dtype=dtype)

    def project_target_states(hidden):
        return projection(hidden.to(device="cpu", dtype=torch.float32))

    embeddings.forward = lookup_token_ids
    head.forward = project_target_states


def save_adapter(model, directory):
    directory.mkdir()
    model.save_pretrained(directory, safe_serialization=True)


def status_token_pair(tokenizer):
    examples = [
        tokenizer.encode(
            json.dumps({"status": state, "claims": []}, separators=(",", ":")), add_special_tokens=False
        )
        for state in ("answerable", "insufficient")
    ]
    for position, (positive, negative) in enumerate(zip(*examples, strict=False)):
        if positive != negative:
            return position, positive, negative
    raise ValueError("分词器未区分可以回答与证据不足")


def compute_loss(
    model,
    encoded,
    target,
    device,
    decisions=None,
    decision_weight=0.0,
    *,
    status_pair=None,
    status_weight=0.0,
    answerable=None,
):
    import torch.nn.functional as F

    indices = update_input(encoded, target).to(device)
    outputs = model(**move(encoded, device), use_cache=False, logits_to_keep=indices)
    logits = outputs.logits.squeeze(0)
    if logits.shape[0] != target.numel():
        raise ValueError("The decoder did not restrict logits to the assistant continuation")
    loss = F.cross_entropy(logits.float(), target.to(logits.device), reduction="none")
    mean = loss.mean()
    if decisions is not None:
        mean = (mean + decision_weight * loss[decisions.to(logits.device)].mean()) / (1 + decision_weight)
    if status_pair is not None and answerable is not None:
        index, positive, negative = status_pair
        if target[index].item() != (positive if answerable else negative):
            raise ValueError("状态词元与训练目标未对齐")
        gap = logits[index, positive].float() - logits[index, negative].float()
        signed = gap if answerable else -gap
        mean = (mean + status_weight * F.softplus(1.0 - signed)) / (1 + status_weight)
    return mean


def fit(args, device):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    if args.prompt_profile == PASSAGE_ID:
        manifest = json.loads((args.data.parent / "manifest.json").read_text(encoding="utf-8"))
        with args.data.open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        if (manifest["format"], manifest["purpose"], manifest["sample_sha256"]) != (
            PASSAGE_ID,
            "train",
            fingerprint,
        ):
            raise ValueError("训练数据与已冻结的证据包清单不一致")
    args.out.mkdir(parents=True, exist_ok=False)
    if device.type != "cuda":
        raise RuntimeError("The training job needs an explicitly allocated CUDA device")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    model = model_load(args.base, device, nf4=args.nf4)
    encoder = Encoder(
        args.base,
        args.max_image_pixels,
        prompt_profile=args.prompt_profile,
        image_position=args.image_position,
        supervise_references=args.supervise_references,
        supervise_answers=args.supervise_answers,
    )
    status_pair = status_token_pair(encoder.tokenizer) if args.status_margin_weight else None
    base_count = sum(parameter.numel() for parameter in model.parameters())
    if not args.nf4 and base_count > 1_000_000_000:
        raise RuntimeError(f"The initialized backbone exceeds the parameter limit: {base_count}")
    layer_pattern = r"\d+"
    if args.last_layers:
        layer_count = model.config.text_config.num_hidden_layers
        tail = "|".join(str(layer) for layer in range(max(0, layer_count - args.last_layers), layer_count))
        layer_pattern = f"(?:{tail})"
    target_modules = LORA_LAYERS[model.config.model_type].format(layer=layer_pattern)
    if args.vision_merger_lora:
        if model.config.model_type != "qwen3_5":
            raise ValueError("The vision merger experiment requires Qwen3.5")
        target_modules = rf"(?:{target_modules}|.*\.visual\.merger\.linear_fc[12])"
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.rank,
                lora_alpha=2 * args.rank,
                lora_dropout=args.dropout,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    if args.offload_vocabulary:
        offload_vocabulary(model)
    model.train()
    trained = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trained or any(
        not re.fullmatch(rf"{target_modules}\.lora_[AB]\.[^.]+\.weight", name) for name, _ in trained
    ):
        raise RuntimeError("LoRA updated weights outside the selected layers")
    if args.vision_merger_lora and not any(".visual.merger." in name for name, _ in trained):
        raise RuntimeError("The Qwen visual merger has no trainable adapter weights")
    options = vars(args).copy()
    dump(
        args.out / "training-config.json",
        {
            **{key: str(value) if isinstance(value, Path) else value for key, value in options.items()},
            "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device),
            "model_type": model.config.model_type,
            "base_stored_parameter_elements": base_count,
            "initialized_adapter_sha256": hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            if args.adapter
            else None,
            "trainable_parameters": sum(parameter.numel() for _, parameter in trained),
            "lora_modules": [name for name, _ in trained],
        },
    )
    trainable = [parameter for _, parameter in trained]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, fused=True)
    rows = read_rows(args.data)
    if args.limit:
        # Keep all task/modalities represented in the smoke run.
        by_group = defaultdict(list)
        for row in rows:
            by_group[(row["task"], bool(row["images"]))].append(row)
        flattened = [group[i] for i in range(args.limit) for group in by_group.values() if len(group) > i]
        rows = flattened[: args.limit]
    optimizer.zero_grad(set_to_none=True)
    step = 0
    start = time.monotonic()
    planned_steps = args.epochs * math.ceil(len(rows) / args.grad_accum)
    with (args.out / "progress.jsonl").open("x", encoding="utf-8") as progress:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(rows)
            accum_count, loss_sum, skip = 0, 0.0, 0
            for index, row in enumerate(rows, 1):
                encoded, _ = encoder.inputs(row, args.data.parent)
                target, decisions = (
                    encoder.target(row, include_decisions=True)
                    if args.decision_weight
                    else (encoder.target(row), None)
                )
                length = encoded["input_ids"].shape[1] + target.numel()
                if length > args.max_sequence:
                    skip += 1
                else:
                    loss = compute_loss(
                        model,
                        encoded,
                        target,
                        device,
                        decisions,
                        args.decision_weight,
                        status_pair=status_pair,
                        status_weight=args.status_margin_weight,
                        answerable=row["target"]["status"] == "answerable"
                        if row["task"] == "answer"
                        else None,
                    )
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss for {row['id']}")
                    loss.backward()
                    loss_sum += float(loss.detach())
                    accum_count += 1
                if accum_count and (accum_count == args.grad_accum or index == len(rows)):
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.div_(accum_count)
                    gradient = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                    warmup = min(12, max(1, planned_steps // 10))
                    decay = max(0.20, 1 - (step - warmup) / max(1, planned_steps - warmup))
                    lr = args.lr * (min(1.0, (step + 1) / warmup) if step < warmup else decay)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    status = {
                        "epoch": epoch,
                        "step": step,
                        "row": index,
                        "rows": len(rows),
                        "loss": round(loss_sum / accum_count, 6),
                        "grad_norm": round(float(gradient), 6),
                        "lr": lr,
                        "skipped": skip,
                        "seconds": round(time.monotonic() - start, 2),
                    }
                    print(json.dumps(status), file=progress)
                    progress.flush()
                    if step == 1 or step % 10 == 0:
                        print(json.dumps(status), flush=True)
                    if args.save_steps and step % args.save_steps == 0:
                        save_adapter(model, args.out / f"step-{step}")
                    accum_count, loss_sum = 0, 0.0
            if skip > max(1, len(rows) * 0.05):
                raise RuntimeError(f"Too many oversize rows at epoch {epoch}: {skip}")
            save_adapter(model, args.out / f"epoch-{epoch}")
            print(f"saved epoch {epoch}, skipped {skip}/{len(rows)}", flush=True)
    dump(
        args.out / "completed.json",
        {
            "rows_per_epoch": len(rows),
            "epochs": args.epochs,
            "optimizer_steps": step,
            "seconds": round(time.monotonic() - start, 2),
            "torch_peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        },
    )


def merge(args, device):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    args.out.mkdir(parents=True, exist_ok=False)
    merged = model_load(args.base, device, bf16=args.merge_base_bf16)
    if not args.base_only:
        if args.adapter is None:
            raise ValueError("Merge requires an evaluated adapter path")
        tuned = PeftModel.from_pretrained(merged, args.adapter, is_trainable=False)
        merged = tuned.merge_and_unload(safe_merge=True)
    source_dtype = str(merged.dtype)
    merged = merged.to(dtype=torch.bfloat16)
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base, local_files_only=True).save_pretrained(args.out)
    dump(
        args.out / "merge-record.json",
        {
            "base": str(args.base),
            "merge_dtype": source_dtype,
            "adapter": str(args.adapter),
            "adapter_sha256": hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            if args.adapter
            else None,
            "parameters": sum(parameter.numel() for parameter in merged.parameters()),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "eval", "merge"])
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-only", action="store_true", help="Export the matched unadapted baseline")
    parser.add_argument("--merge-base-bf16", action="store_true", help="Load and merge the base in BF16")
    parser.add_argument("--server-url", default="")
    parser.add_argument("--server-model", default="")
    parser.add_argument("--server-identity", default="")
    parser.add_argument(
        "--resume-eval", action="store_true", help="Continue a matching local server evaluation"
    )
    parser.add_argument(
        "--prompt-profile",
        default="standard",
        choices=("standard", "compact", "focused", "concise", EVIDENCE_FIRST, PASSAGE_ID),
    )
    parser.add_argument("--image-position", default="last", choices=("last", "first"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-image-pixels", default=655360, type=int)
    parser.add_argument("--max-new-tokens", default=320, type=int)
    parser.add_argument("--max-sequence", default=6144, type=int)
    parser.add_argument("--post-review", action="store_true")
    parser.add_argument("--cited-review", action="store_true")
    parser.add_argument("--polar-review-form", choices=("bare", "explicit"), default="bare")
    parser.add_argument("--select-before-answer", action="store_true")
    parser.add_argument("--rank", default=16, type=int)
    parser.add_argument("--last-layers", default=0, type=int)
    parser.add_argument(
        "--vision-merger-lora", action="store_true", help="Also train Qwen3.5's visual merger linear layers"
    )
    parser.add_argument("--fast-gdn", action="store_true")
    parser.add_argument("--offload-vocabulary", action="store_true")
    parser.add_argument(
        "--nf4", action="store_true", help="Quantize frozen weights during CUDA training only"
    )
    parser.add_argument("--epochs", default=2, type=int)
    parser.add_argument("--dropout", default=0.05, type=float)
    parser.add_argument("--decision-weight", default=0.0, type=float)
    parser.add_argument("--status-margin-weight", default=0.0, type=float)
    parser.add_argument("--supervise-references", action="store_true")
    parser.add_argument("--supervise-answers", action="store_true")
    parser.add_argument("--lr", default=1.5e-4, type=float)
    parser.add_argument("--grad-accum", default=6, type=int)
    parser.add_argument("--save-steps", default=0, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.base_only and (args.command != "merge" or args.adapter):
        parser.error("--base-only is only available for exporting an unadapted baseline")
    if args.cited_review and (
        not args.post_review or args.command != "eval" or args.prompt_profile != PASSAGE_ID
    ):
        parser.error("--cited-review 只用于原文编号模型的离线二次复核")
    if args.select_before_answer and args.command != "eval":
        parser.error("--select-before-answer is only available for evaluation")
    if args.polar_review_form == "explicit" and (args.command != "eval" or not args.post_review):
        parser.error("复述原问句的条件仅用于生成后的复核")
    if args.select_before_answer and args.prompt_profile == PASSAGE_ID:
        parser.error("段落编号实验直接联合生成答案与证据编号")
    if args.merge_base_bf16 and args.command != "merge":
        parser.error("--merge-base-bf16 is only available for merging")
    if args.command != "merge" and args.data is None:
        parser.error("--data is required for train and eval")
    if bool(args.server_url) != bool(args.server_model) or (args.server_url and args.command != "eval"):
        parser.error("--server-url and --server-model are only available together for eval")
    if args.server_identity and (
        not args.server_url or not re.fullmatch(r"[a-f0-9]{64}", args.server_identity)
    ):
        parser.error("--server-identity requires a local evaluation server and a SHA-256 digest")
    if args.resume_eval and not args.server_identity:
        parser.error("--resume-eval requires --server-identity")
    if args.workers not in (1, 2, 4) or (args.workers != 1 and not args.server_url):
        parser.error("--workers supports 1, 2, or 4 slots on a local server")
    if (
        not math.isfinite(args.decision_weight)
        or args.decision_weight < 0
        or (args.decision_weight and args.command != "train")
    ):
        parser.error("--decision-weight must be a nonnegative finite training weight")
    if (args.supervise_references or args.supervise_answers) and not args.decision_weight:
        parser.error("Extra token supervision requires --decision-weight on a training run")
    if (
        not math.isfinite(args.status_margin_weight)
        or args.status_margin_weight < 0
        or (args.status_margin_weight and (args.command != "train" or args.prompt_profile != PASSAGE_ID))
    ):
        parser.error("--status-margin-weight requires a nonnegative finite weight for passage training")
    if args.nf4 and (args.command != "train" or not args.device.startswith("cuda")):
        parser.error("--nf4 is only supported for CUDA training")
    if args.vision_merger_lora and (args.command != "train" or args.adapter or args.nf4):
        parser.error("--vision-merger-lora requires training a new adapter on BF16 weights")
    if args.server_url:
        if args.fast_gdn:
            parser.error("--fast-gdn configures the local PyTorch backend")
        evaluate(args, None)
        return
    import torch

    device = torch.device(args.device)
    if args.fast_gdn:
        if device.type != "cuda":
            parser.error("--fast-gdn requires CUDA")
        accelerate_gated_delta()
    {"train": fit, "eval": evaluate, "merge": merge}[args.command](args, device)


if __name__ == "__main__":
    main()
