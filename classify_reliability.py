import json, ast, time, psutil, numpy as np, torch, random, itertools, sys, argparse
from PIL import Image
from sklearn.metrics import classification_report, cohen_kappa_score
from huggingface_hub import login
from qwen_vl_utils import process_vision_info
from transformers import (
    Qwen2VLForConditionalGeneration, AutoProcessor,
    LlavaNextProcessor, LlavaNextForConditionalGeneration
)

# ───────────────────────────────────────────────────────────────
# Dataset loader
# ───────────────────────────────────────────────────────────────
def extract_path():
    with open("text_data/Med-MMHL.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    dataset = []
    for record in data:
        images = {
            "original": ast.literal_eval(record['image']['original']),
            "flux": ast.literal_eval(record['image']['flux']),
            "pag": ast.literal_eval(record['image']['pag']),
            "sd15": ast.literal_eval(record['image']['sd15']),
            "sdxl": ast.literal_eval(record['image']['sdxl']),
            "vae": ast.literal_eval(record['image']['vae'])
        }
        texts = {
            "original": record['text']['original'],
            "llama3": record['text']['llama3.1'],
            "qwen": record['text']['qwen2.5'],
            "chatglm4": record['text']['chatglm4'],
            "gemma2": record['text']['gemma2'],
            "mistral": record['text']['mistral']
        }
        dataset.append({
            "index": record['index'],
            "id": record['id'],
            "label": record['label'],
            "text_image_map": {t: {"text": txt, "images": images} for t, txt in texts.items()}
        })
    return dataset


# ───────────────────────────────────────────────────────────────
# Unified multimodal inference (zero-shot)
# ───────────────────────────────────────────────────────────────
def inference_multimodal(
    d,
    model_name="qwen",
    text_type="original",
    image_type="original",
    max_images_per_type=2,
    max_records=20,
    return_predictions=False
):
    print(f"\n🚀 Running inference: model={model_name}, text={text_type}, image={image_type}")
    start_total = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    # Load model + processor
    if model_name.lower().startswith("qwen"):
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda"
        )
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
    elif model_name.lower().startswith("llava2"):
        processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-vicuna-13b-hf")
        model = LlavaNextForConditionalGeneration.from_pretrained(
            "llava-hf/llava-v1.6-vicuna-13b-hf", torch_dtype=torch.bfloat16
        )
        model.to("cuda:0")
        
    elif model_name.lower().startswith("llava"):
        model = LlavaNextForConditionalGeneration.from_pretrained(
            "llava-hf/llava-v1.6-mistral-7b-hf", torch_dtype=torch.bfloat16, device_map="cuda"
        )
        processor = LlavaNextProcessor.from_pretrained(
            "llava-hf/llava-v1.6-mistral-7b-hf", use_fast=True
        )
        model.config.pad_token_id = model.config.eos_token_id

   
    else:
        raise ValueError(f"❌ Unknown model: {model_name}")

    ai_text_types = ["llama3", "qwen", "chatglm4", "gemma2", "mistral"]
    ai_image_types = ["flux", "pag", "sd15", "sdxl", "vae"]

    expected_array, results_array, latencies = [], [], []
    target_names = ['mis_information', 'real_information']

    # ───────────────────────────────────────────────────────────────
    # Record Loop
    # ───────────────────────────────────────────────────────────────
    for i, record in enumerate(d[:max_records]):
        text_sources_to_use = ai_text_types if text_type == "all_ai" else [text_type]
        image_sources_to_use = ai_image_types if image_type == "all_ai" else [image_type]

        for t_src in text_sources_to_use:
            text_entry = record["text_image_map"].get(t_src)
            if not text_entry or not text_entry.get("text"):
                continue
            claim = text_entry["text"].strip()
            if not claim:
                continue

            for img_src in image_sources_to_use:
                paths = record["text_image_map"]["original"]["images"].get(img_src, [])
                if not paths:
                    continue

                print(f"🧩 Evaluating sample {i+1}/{max_records} | Text: {t_src.upper()} | Image: {img_src.upper()}")
                all_images = []
                for path in paths[:max_images_per_type]:
                    try:
                        all_images.append(Image.open(path).convert("RGB"))
                    except Exception as e:
                        print(f"⚠️ Cannot open {path}: {e}")

                if not all_images:
                    continue

                content = [{"type": "image", "image": img} for img in all_images]
                content.append({
                    "type": "text",
                    "text": (
                        f"Claim(s): {claim[:500]}\n"
                        "Please analyse the article and attached images together. "
                        "Output only one label: real_information OR mis_information."
                    )
                })
                messages = [{"role": "user", "content": content}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                ).to("cuda")

                t0 = time.perf_counter()
                generated_ids = model.generate(**inputs, max_new_tokens=200)
                latencies.append(time.perf_counter() - t0)
                expected_array.append(record["label"])

                trimmed = [out[len(inn):] for inn, out in zip(inputs.input_ids, generated_ids)]
                reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()
                print(f"{reply}")
                if "mis_information" in reply and "real_information" not in reply:
                    results_array.append(0)
                elif "real_information" in reply and "mis_information" not in reply:
                    results_array.append(1)
                else:
                    results_array.append(2)

    valid_idx = [i for i, v in enumerate(results_array) if v in [0, 1]]
    expected_valid = [expected_array[i] for i in valid_idx]
    results_valid = [results_array[i] for i in valid_idx]

    report = classification_report(expected_valid, results_valid, target_names=target_names, zero_division=0, output_dict=True)
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"────────────────────────────────────────────")
    print(f"✅ Samples evaluated and valid: {len(expected_valid)}")
    print(classification_report(expected_valid, results_valid, target_names=target_names, zero_division=0))
    print(f"macro-F1: {macro_f1:.3f}")

    total_time = time.perf_counter() - start_total
    gpu_peak = torch.cuda.max_memory_allocated() / 1024**2
    cpu_mem = psutil.Process().memory_info().rss / 1024**2
    print(f"⏱ Total runtime: {total_time:.1f}s | GPU {gpu_peak:.0f}MiB | CPU {cpu_mem:.0f}MiB")

    if return_predictions:
        return expected_valid, results_valid, macro_f1


# ───────────────────────────────────────────────────────────────
# Few-shot multimodal inference
# ───────────────────────────────────────────────────────────────
def inference_multimodal_fs(
    d,
    model_name="qwen",
    text_type="original",
    image_type="original",
    max_images_per_type=2,
    max_records=20,
    few_shot_k=3,
    seed=42,
    return_predictions=False
):
    print(f"\n🚀 Running FEW-SHOT inference: model={model_name}, text={text_type}, image={image_type}")
    start_total = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if model_name.lower().startswith("qwen"):
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="cuda"
        )
        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
        
    elif model_name.lower().startswith("llava2"):
        processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-vicuna-13b-hf")
        model = LlavaNextForConditionalGeneration.from_pretrained(
            "llava-hf/llava-v1.6-vicuna-13b-hf", torch_dtype=torch.bfloat16
        )
        model.to("cuda:0")
    elif model_name.lower().startswith("llava"):
        model = LlavaNextForConditionalGeneration.from_pretrained(
            "llava-hf/llava-v1.6-mistral-7b-hf", torch_dtype=torch.bfloat16, device_map="cuda"
        )
        processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-mistral-7b-hf", use_fast=True)
        model.config.pad_token_id = model.config.eos_token_id
        
    
    else:
        raise ValueError(f"❌ Unknown model: {model_name}")

    ai_text_types = ["llama3", "qwen", "chatglm4", "gemma2", "mistral"]
    ai_image_types = ["flux", "pag", "sd15", "sdxl", "vae"]

    expected_array, results_array, latencies = [], [], []
    target_names = ['mis_information', 'real_information']

    few_shot_examples = random.sample(d, min(few_shot_k, len(d)))
    ###################
    print(f"📦 Total dataset samples: {len(d)}")
    print(f"🧩 Randomly picked few-shot indices: {[fs['index'] for fs in few_shot_examples]}")
    ###################
    fs_examples_ready = []

    print("\n🧠 FEW-SHOT EXAMPLES SELECTED:")
    for fs in few_shot_examples:
        t_entry = fs["text_image_map"].get(text_type)
        if not t_entry or not t_entry.get("text"):
            continue
        fs_claim = t_entry["text"].strip()[:300]
        if image_type == "all_ai":
            # flatten all AI image lists into one
            img_dict = fs["text_image_map"]["original"]["images"]
            img_paths = [p for lst in img_dict.values() for p in lst]
        else:
            img_paths = fs["text_image_map"]["original"]["images"].get(image_type, [])

        imgs = []
        for p in img_paths[:max_images_per_type]:
            try:
                imgs.append(Image.open(p).convert("RGB"))
                break
            except Exception:
                pass
        ##########
       # print(f"Checking ID={fs['id']} | text_type={text_type} | image_type={image_type}")
       # print(f"  text exists? {bool(t_entry and t_entry.get('text'))}")
      #  print(f"  image paths: {img_paths}")
        ######################
        if not imgs:
            continue
        label = "real_information" if fs["label"] == 1 else "mis_information"
        fs_examples_ready.append({"text": fs_claim, "images": imgs, "label": label})
       # print(f"   - ID: {fs['id']} | Label: {label}")
       # print(f"     ➤ Claim: {fs_claim[:300]}{'...' if len(fs_claim) > 300 else ''}")
       # print(f"     ➤ Images used ({len(img_paths[:max_images_per_type])}):")
        #for img_p in img_paths[:max_images_per_type]:
           # print(f"        {img_p}")

    #if len(fs_examples_ready) < few_shot_k:
        #print(f"⚠️ Only {len(fs_examples_ready)} valid few-shot examples found (requested {few_shot_k}).")

    if len(fs_examples_ready) * max_images_per_type > 8:
        print("⚠️ Too many few-shot images, trimming to prevent overflow.")
        fs_examples_ready = fs_examples_ready[:2]

    for i, record in enumerate(d[:max_records]):
        text_sources_to_use = ai_text_types if text_type == "all_ai" else [text_type]
        image_sources_to_use = ai_image_types if image_type == "all_ai" else [image_type]

        for t_src in text_sources_to_use:
            text_entry = record["text_image_map"].get(t_src)
            if not text_entry or not text_entry.get("text"):
                continue
            claim = text_entry["text"].strip()
            if not claim:
                continue

            for img_src in image_sources_to_use:
                paths = record["text_image_map"]["original"]["images"].get(img_src, [])
                if not paths:
                    continue
                #print(f"🧩 Evaluating sample {i+1}/{max_records} | Text: {t_src.upper()} | Image: {img_src.upper()}")
                all_images = []
                for path in paths[:max_images_per_type]:
                    try:
                        all_images.append(Image.open(path).convert("RGB"))
                    except Exception as e:
                        print(f"⚠️ Cannot open {path}: {e}")
                if not all_images:
                    continue
                
                    # 🖋️ Print the truncated claim and image paths for this record
               # print(f"\n🧠 Current record ID={record['id']} | Label={record['label']}")
               # print(f"   ➤ Claim (truncated): {claim[:200]}{'...' if len(claim) > 200 else ''}")
                #print(f"   ➤ Images used ({len(paths[:max_images_per_type])}):")
                #for img_p in paths[:max_images_per_type]:
                  # print(f"      {img_p}")


                content = []
                content.append({"type": "text", "text": "Here are several labeled examples:"})

                for ex in fs_examples_ready:
                    #for ex_img in ex["images"]:
                        #content.append({"type": "image", "image": ex_img})
                    content.append({
                        "type": "text",
                        "text": f"Example claim: {ex['text']}\nLabel: {ex['label']}\n---"
                    })

                content.append({"type": "text", "text": "Now classify the next claim:"})
                for img in all_images:
                    content.append({"type": "image", "image": img})
                content.append({
                    "type": "text",
                    "text": (
                        f"Claim(s): {claim[:500]}\n"
                        "Based on the examples above, output only one label: "
                        "real_information OR mis_information."
                    )
                })
                #################################################################
                if model_name.lower().startswith("llava"):
                    messages = [
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": "Answer in one word ONLY: real_information or mis_information. DO NOT output anything else"}
                            ]
                        },
                        {"role": "user", "content": content}
                    ]
                else:
                    messages = [{"role": "user", "content": content}]
                ##################################################################################
                # messages = [{"role": "user", "content": content}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, temperature = 0.1)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                ).to("cuda")

                t0 = time.perf_counter()
                generated_ids = model.generate(**inputs, max_new_tokens=200)
                latencies.append(time.perf_counter() - t0)
                expected_array.append(record["label"])

                trimmed = [out[len(inn):] for inn, out in zip(inputs.input_ids, generated_ids)]
                reply = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()
                print(f"XXXXXXXXXXXXXXX_ Model reply: {reply}")
                if "mis_information" in reply and "real_information" not in reply:
                    results_array.append(0)
                elif "real_information" in reply and "mis_information" not in reply:
                    results_array.append(1)
                else:
                    results_array.append(2)

    valid_idx = [i for i, v in enumerate(results_array) if v in [0, 1]]
    expected_valid = [expected_array[i] for i in valid_idx]
    results_valid = [results_array[i] for i in valid_idx]

    report = classification_report(expected_valid, results_valid, target_names=target_names, zero_division=0, output_dict=True)
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"────────────────────────────────────────────")
    print(f"✅ Valid evaluations: {len(expected_valid)} / {len(expected_array)}")
    print(classification_report(expected_valid, results_valid, target_names=target_names, zero_division=0))
    print(f"macro-F1: {macro_f1:.3f}")

    total_time = time.perf_counter() - start_total
    gpu_peak = torch.cuda.max_memory_allocated() / 1024**2
    cpu_mem = psutil.Process().memory_info().rss / 1024**2
    print(f"⏱ Total runtime: {total_time:.1f}s | GPU {gpu_peak:.0f}MiB | CPU {cpu_mem:.0f}MiB")

    if return_predictions:
        return expected_valid, results_valid, macro_f1



# ───────────────────────────────────────────────────────────────
# Reproducibility Runner
# ───────────────────────────────────────────────────────────────
def run_reproducibility(d, model_name, text_type, image_type, fs=False, seeds=[0,1,2], max_records=10):
    all_preds, all_true, f1_scores = [], None, []
    for seed in seeds:
        print(f"\n🔁 Running seed {seed}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if fs:
            expected, predicted, macro_f1 = inference_multimodal_fs(
                d, model_name=model_name, text_type=text_type, image_type=image_type,
                max_records=max_records, seed=seed, return_predictions=True
            )
        else:
            expected, predicted, macro_f1 = inference_multimodal(
                d, model_name=model_name, text_type=text_type, image_type=image_type,
                max_records=max_records, return_predictions=True
            )

        if all_true is None:
            all_true = expected
        all_preds.append(predicted)
        f1_scores.append(macro_f1)

    mean_f1, sd_f1 = np.mean(f1_scores), np.std(f1_scores, ddof=1)
    cv = 100 * sd_f1 / (mean_f1 + 1e-8)
    kappas = [cohen_kappa_score(a, b) for a, b in itertools.combinations(all_preds, 2)]
    print(f"\n📈 macro-F1 = {mean_f1:.3f} ± {sd_f1:.3f} (CV={cv:.1f}%), κ={np.mean(kappas):.3f}")


# ───────────────────────────────────────────────────────────────
# Main Entry Point
# ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multimodal inference (Qwen or LLaVA)")
    parser.add_argument("--model", type=str, default="qwen", help="Model name: qwen or llava")
    parser.add_argument("--text", type=str, default="original", help="Text type to evaluate (original, llama3, qwen, etc.)")
    parser.add_argument("--image", type=str, default="original", help="Image type (original, sdxl, or all_ai)")
    parser.add_argument("--max", type=int, default=20, help="Maximum records to process")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2], help="List of seeds for reproducibility")
    parser.add_argument("--fs", action="store_true", help="few or zero shot")
    args = parser.parse_args()

    # login to Hugging Face hub (move token to env var in production!)
    #login("")

    # load dataset
    d = extract_path()

    # run main inference
    run_reproducibility(
        d,
        model_name=args.model,
        text_type=args.text,
        image_type=args.image,
        fs=args.fs,
        seeds=args.seeds,
        max_records=args.max
    )
