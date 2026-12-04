"""مولّد تلقائياً — مكتبة rotary_embedding_torch لـ APL.

مكتبة rotary_embedding_torch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية rotary_embedding_torch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

ROTARY_EMBEDDING_TORCH_FUNCS = {
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_ابلي_روتاري_يمب": "rotary_embedding_torch.rotary_embedding_torch.apply_rotary_emb",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_ابلي_ليرنيد_روتاتيونس": "rotary_embedding_torch.rotary_embedding_torch.apply_learned_rotations",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_افتراضي": "rotary_embedding_torch.rotary_embedding_torch.default",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_برودكات": "rotary_embedding_torch.rotary_embedding_torch.broadcat",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_دوّر_هالف": "rotary_embedding_torch.rotary_embedding_torch.rotate_half",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_جلب_اكسيال_فريقس": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.get_axial_freqs",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_جلب_تسلسل_بوس": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.get_seq_pos",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_جلب_سكال": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.get_scale",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_دوّر_كويريس_اند_مفاتيح": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.rotate_queries_and_keys",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_دوّر_كويريس_ور_مفاتيح": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.rotate_queries_or_keys",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_دوّر_كويريس_ويث_مخزّن_مفاتيح": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.rotate_queries_with_cached_keys",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_فوروارد": "rotary_embedding_torch.rotary_embedding_torch.RotaryEmbedding.forward",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_شريحة_عند_ديم": "rotary_embedding_torch.rotary_embedding_torch.slice_at_dim",
    "روتاري_يمبيدينج_تورتش_روتاري_يمبيدينج_تورتش_يكسيستس": "rotary_embedding_torch.rotary_embedding_torch.exists",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_افتراضي": "rotary_embedding_torch.flash_attn_with_rotary.default",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_جلب_فلاش_اتينتيون_فوسيد": "rotary_embedding_torch.flash_attn_with_rotary.get_flash_attention_fused",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_ريفيرينك_فلاش_اتينتيون": "rotary_embedding_torch.flash_attn_with_rotary.reference_flash_attention",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_فلاش_اتينتيون_فوسيد": "rotary_embedding_torch.flash_attn_with_rotary.FlashAttentionFused",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_فلاش_اتينتيون_فوسيد_باكوارد": "rotary_embedding_torch.flash_attn_with_rotary.FlashAttentionFused.backward",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_فلاش_اتينتيون_فوسيد_فوروارد": "rotary_embedding_torch.flash_attn_with_rotary.FlashAttentionFused.forward",
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_يكسيستس": "rotary_embedding_torch.flash_attn_with_rotary.exists",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_جلب_فلاش_اتينتيون_فوسيد": "rotary_embedding_torch.flash_fused_rotary.get_flash_attention_fused",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_دوّر_هالف_باكوارد": "rotary_embedding_torch.flash_fused_rotary.rotate_half_backward",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_ريفيرينك_فلاش_اتينتيون": "rotary_embedding_torch.flash_fused_rotary.reference_flash_attention",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_فلاش_اتينتيون_فوسيد": "rotary_embedding_torch.flash_fused_rotary.FlashAttentionFused",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_فلاش_اتينتيون_فوسيد_باكوارد": "rotary_embedding_torch.flash_fused_rotary.FlashAttentionFused.backward",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_فلاش_اتينتيون_فوسيد_فوروارد": "rotary_embedding_torch.flash_fused_rotary.FlashAttentionFused.forward",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_يكسيستس": "rotary_embedding_torch.flash_fused_rotary.exists",
}

ROTARY_EMBEDDING_TORCH_CONSTS = {
    "روتاري_يمبيدينج_تورتش_فلاش_اتن_ويث_روتاري_تريتون_افيلابل": "rotary_embedding_torch.flash_attn_with_rotary.TRITON_AVAILABLE",
    "روتاري_يمبيدينج_تورتش_فلاش_فوسيد_روتاري_تريتون_افيلابل": "rotary_embedding_torch.flash_fused_rotary.TRITON_AVAILABLE",
}

IMPORT_MODULES = ['rotary_embedding_torch', 'rotary_embedding_torch.flash_attn_with_rotary', 'rotary_embedding_torch.flash_fused_rotary', 'rotary_embedding_torch.rotary_embedding_torch']
IMPORT_CHECK = r"(?<![\w.])(?:rotary_embedding_torch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

ROTARY_EMBEDDING_TORCH_HELP = [
    "# rotary_embedding_torch - مكتبة rotary_embedding_torch للغة APL",
]

_ROTARY_EMBEDDING_TORCH_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _rotary_embedding_torch_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in ROTARY_EMBEDDING_TORCH_CONSTS:
        return ROTARY_EMBEDDING_TORCH_CONSTS[word]
    if word in ROTARY_EMBEDDING_TORCH_FUNCS:
        return ROTARY_EMBEDDING_TORCH_FUNCS[word] + (open_paren or "")
    return match.group(0)


def ROTARY_EMBEDDING_TORCH_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _ROTARY_EMBEDDING_TORCH_TOKEN.sub(_rotary_embedding_torch_replace, text)
