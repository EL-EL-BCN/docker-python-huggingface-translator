import os
from flask import Flask, request, jsonify
from bs4 import BeautifulSoup, NavigableString
import threading, logging, re
from transformers import (
    MarianMTModel,
    MarianTokenizer,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)
import torch
import ctranslate2
import pyonmttok

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

MODEL_MAP = {
    'es': 'Helsinki-NLP/opus-mt-en-es',
    'ca': 'projecte-aina/aina-translator-en-ca',
    'fr': 'Helsinki-NLP/opus-mt-en-fr',
    'de': 'Helsinki-NLP/opus-mt-en-de',
    'it': 'Helsinki-NLP/opus-mt-en-it',
    'nl': 'Helsinki-NLP/opus-mt-en-nl',
    'da': 'Helsinki-NLP/opus-mt-en-da',
    'no': 'Confused404/eng-gmq-finetuned_v2-no',
    'sv': 'Helsinki-NLP/opus-mt-en-sv',
    'fi': 'Helsinki-NLP/opus-mt-en-fi',
}

MODEL_CACHE = {}
CACHE_LOCK = threading.Lock()
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
logging.info(f"Device: {DEVICE}")


# ---------------- MODEL LOADING ----------------

def load_model(name):
    with CACHE_LOCK:
        if name in MODEL_CACHE:
            return MODEL_CACHE[name]

        lang_code = name.split("-")[-1]
        local_path = os.path.join("/models", lang_code)

        # ---------------- AINA CATALAN ----------------
        if name == "projecte-aina/aina-translator-en-ca":
            tokenizer = pyonmttok.Tokenizer(
                mode="none",
                sp_model_path=f"{local_path}/spm.model"
            )
            model = ctranslate2.Translator(local_path)
            MODEL_CACHE[name] = (tokenizer, model)
            return MODEL_CACHE[name]

        # ---------------- NORWEGIAN (ByT5) ----------------
        if "Confused404" in name:
            tokenizer = AutoTokenizer.from_pretrained(local_path, use_fast=False)
            model = AutoModelForSeq2SeqLM.from_pretrained(local_path)
            model.to(DEVICE)
            model.eval()
            MODEL_CACHE[name] = (tokenizer, model)
            return MODEL_CACHE[name]

        # ---------------- MARIAN MODELS ----------------
        tokenizer = MarianTokenizer.from_pretrained(local_path, use_fast=False)
        model = MarianMTModel.from_pretrained(local_path)
        model.to(DEVICE)
        model.eval()

        MODEL_CACHE[name] = (tokenizer, model)
        return MODEL_CACHE[name]


# ---------------- LOW-LEVEL TRANSLATION ----------------

def translate_texts(texts, tokenizer, model):
    if not texts:
        return []
    batch = tokenizer(texts, return_tensors='pt', truncation=True, padding=True)
    for k, v in batch.items():
        batch[k] = v.to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **batch,
            max_length=512,
            num_beams=4,
            early_stopping=True
        )
    return [tokenizer.decode(t, skip_special_tokens=True) for t in out]


def translate_single(text, tokenizer, model):
    batch = tokenizer([text], return_tensors='pt', truncation=True, padding=True)
    for k, v in batch.items():
        batch[k] = v.to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **batch,
            max_length=512,
            num_beams=4,
            early_stopping=True
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


# ---------------- AINA CATALAN TRANSLATION ----------------

def translate_single_ca(text, tokenizer, model):
    text = text.strip()
    tokens, _ = tokenizer.tokenize(text)
    result = model.translate_batch([tokens])[0]
    detok = tokenizer.detokenize(result[0]["tokens"])
    return detok


# ---------------- CLEANUP FUNCTIONS -------------------

def cleanup_swedish_hallucinations(text: str) -> str:
    text = re.sub(r'\bOrdförande\b\.?$', '', text, flags=re.IGNORECASE).strip()
    return text


def cleanup_wiki_citations(text: str) -> str:
    patterns = [
        r'==\s*Note\s*==',
        r'==\s*Bibliografia\s*==',
        r'==\s*Altri progetti\s*==',
        r'==\s*Collegamenti esterni\s*==',
        r'\*\s*Sito ufficiale',
        r'==\s*Evoluzione demografica\s*==',
    ]
    for p in patterns:
        text = re.sub(p, '', text, flags=re.IGNORECASE)
    return text


def cleanup_dotspam(text: str) -> str:
    text = re.sub(r'\.{3,}', '', text)
    text = re.sub(r'<b>\s*(\d{4})[^<]*</b>', r'<b>\1</b>', text)
    return text


def cleanup_italian_grammar(text: str) -> str:
    text = re.sub(r'(?<!\s)<b>', r' <b>', text)
    text = re.sub(r'</b>(?!\s)', r'</b> ', text)
    text = re.sub(r'La\s+<b>', r'La <b>', text)
    text = re.sub(r'Il\s+<b>', r'Il <b>', text)
    text = re.sub(r'Lo\s+<b>', r'Lo <b>', text)
    text = re.sub(r'torri completato', 'torri completate', text, flags=re.IGNORECASE)
    text = re.sub(r'<b>pietre miliari', '<b>Pietre miliari', text)
    text = re.sub(
        r'il XX secolo\s*<b>Basilica di Antoni Gaudí</b>',
        r'la <b>basilica di Antoni Gaudí</b> del XX secolo',
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(r'\s{2,}', ' ', text)
    return text


def cleanup_german_grammar(text: str) -> str:
    text = re.sub(r'\bresidiert in\b', 'befindet sich in', text)
    text = re.sub(r'==.*?==', '', text)
    text = re.sub(r'\*\s*Offizielle Website.*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'<b>([^<]+?)\.\s*Dieses', r'<b>\1</b>. Dieses', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text


def cleanup_danish_grammar(text: str) -> str:
    text = re.sub(r'(?<!\s)<b>', r' <b>', text)
    text = re.sub(r'</b>(?!\s)', r'</b> ', text)
    text = re.sub(r'\bbor i Barcelona\b', 'ligger i Barcelona', text)
    text = re.sub(r'Antoni Gaudí basilica', 'Antoni Gaudís basilika', text)
    text = re.sub(r'byggeri milepæle', 'byggeriets milepæle', text)
    text = re.sub(r'\bCrypt\b', 'krypten', text, flags=re.IGNORECASE)
    text = re.sub(r'World Heritage Sites', 'verdensarvssteder', text, flags=re.IGNORECASE)
    text = re.sub(r'Hr\. formand!?', '', text)
    text = re.sub(r'Evangelist tårne fuldendt', 'Evangelisttårnene fuldendte', text)
    text = re.sub(r'skelet kolonner', 'skeletkolonner', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text


# ---------------- TRANSLATION STRATEGIES ----------------

def translate_html_fragment_node_by_node(html: str, target: str) -> str:
    soup = BeautifulSoup(html, 'html.parser')

    text_nodes = []
    for n in soup.find_all(string=True):
        if not isinstance(n, NavigableString):
            continue
        if n.parent.name in ['script', 'style', 'code', 'pre']:
            continue
        if n.strip() == '':
            continue
        text_nodes.append(n)

    if not text_nodes:
        return str(soup)

    tokenizer, model = load_model(MODEL_MAP[target])
    originals = [str(n).strip() for n in text_nodes]

    if target == "ca":
        translated = [translate_single_ca(t, tokenizer, model) for t in originals]
    else:
        translated = translate_texts(originals, tokenizer, model)

    if target == "sv":
        translated = [cleanup_swedish_hallucinations(t) for t in translated]

    for node, new_text in zip(text_nodes, translated):
        node.replace_with(new_text)

    return str(soup)


def translate_html_fragment_full(html: str, target: str) -> str:
    tokenizer, model = load_model(MODEL_MAP[target])

    if target == "ca":
        return translate_single_ca(html.strip(), tokenizer, model)

    if target == "sv":
        safe = "PLACE: " + html.strip()
        translated = translate_single(safe, tokenizer, model)
        translated = translated.replace("PLATS:", "").replace("PLACE:", "").strip()
        translated = cleanup_swedish_hallucinations(translated)
        return translated

    if target == "fr":
        original = html.strip()

        # Break title-case proper noun pattern
        forced = original[0].lower() + original[1:]

        # Add prefix AFTER forcing lowercase
        safe = "@@@ " + forced

        translated = translate_single(safe, tokenizer, model)

        # Remove ANY prefix variant the model might output
        translated = re.sub(r'[:]*@{2,3}\s*', '', translated).strip()

        # Restore capitalization if original started with uppercase
        if original and original[0].isupper():
            translated = translated[0].upper() + translated[1:]

        return translated

    if target == 'it':
        translated = cleanup_wiki_citations(translated)

    return translated


# ---------------- MAIN DISPATCH ----------------

def translate_html_fragment(html: str, target: str) -> str:

    if target == 'ca':
        return translate_html_fragment_node_by_node(html, target)

    if target == 'no':
        return translate_html_fragment_node_by_node(html, target)

    if target == 'de':
        result = translate_html_fragment_full(html, target)
        result = cleanup_dotspam(result)
        result = cleanup_german_grammar(result)
        return result
    
    if target == 'da':
        result = translate_html_fragment_node_by_node(html, target)
        result = cleanup_danish_grammar(result)
        return result

    if target in ['es', 'fr', 'nl']:
        return translate_html_fragment_full(html, target)

    if target == 'it':
        result = translate_html_fragment_node_by_node(html, target)
        result = cleanup_wiki_citations(result)
        result = cleanup_italian_grammar(result)
        return result

    return translate_html_fragment_node_by_node(html, target)


# ---------------- API ----------------

@app.route('/health', methods=['GET'])
def health():
    return 'ok', 200


@app.route('/translate_batch', methods=['POST'])
def translate_batch():
    payload = request.get_json(force=True)
    fragments = payload.get('fragments', [])
    target = payload.get('target', 'es')

    target = target.strip().lower()
    if "-" in target:
        target = target.split("-")[0]

    if not fragments:
        return jsonify({'error': 'no fragments'}), 400

    results = []

    for f in fragments:
        tid = f.get('id')
        html = f.get('html', '')
        try:
            translated = translate_html_fragment(html, target)
            results.append({'id': tid, 'html': translated})
        except Exception as e:
            logging.exception("Error translating fragment")
            results.append({'id': tid, 'error': str(e)})

    return jsonify({'translated': results})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5100)






