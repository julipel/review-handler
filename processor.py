import logging

from openai import AsyncOpenAI

from config import get_settings
from models import ReviewTone


logger = logging.getLogger("worker.processor")
settings = get_settings()

POSITIVE_MARKERS = {
    "спасибо", "благодар", "отличн", "супер", "класс", "хорош", "понрав",
    "рекоменд", "быстро", "удобно", "прекрас", "идеально", "замечатель",
    "довол", "рад", "love", "great", "awesome", "positive",
}
NEGATIVE_MARKERS = {
    "плохо", "ужас", "отврат", "проблем", "не работает", "ошибка",
    "медленно", "разочар", "сломал", "недовол", "жале", "кошмар", "верну",
    "оправдал", "пропада", "разряжа", "bad", "terrible", "awful", "negative",
}
NEGATIVE_PHRASES = (
    "слишком долго",
    "очень долго",
    "долго ждал",
    "ждал долго",
    "долго ждали",
    "долго отвеч",
)
NEGATION_PREFIXES = ("не ", "нет ", "без ", "ни ")


def _is_negated(text: str, index: int) -> bool:
    prefix = text[max(0, index - 5):index]
    return any(prefix.endswith(negation) or prefix.endswith(negation.strip()) for negation in NEGATION_PREFIXES)


def _score_markers(text: str, markers: set[str]) -> int:
    score = 0
    for marker in markers:
        start = 0
        while True:
            index = text.find(marker, start)
            if index == -1:
                break
            score += -1 if _is_negated(text, index) else 1
            start = index + len(marker)
    return score


def detect_tone_heuristic(review_text: str) -> ReviewTone:
    text = review_text.lower().replace("ё", "е")
    positive_score = _score_markers(text, POSITIVE_MARKERS)
    negative_score = _score_markers(text, NEGATIVE_MARKERS)
    negative_score += sum(1 for phrase in NEGATIVE_PHRASES if phrase in text)

    if negative_score > positive_score:
        return ReviewTone.NEGATIVE
    if positive_score > negative_score:
        return ReviewTone.POSITIVE
    return ReviewTone.NEUTRAL


def parse_tone_label(raw_text: str) -> ReviewTone | None:
    normalized = raw_text.strip().lower().replace("ё", "е")
    for token in normalized.replace(",", " ").split():
        cleaned = token.strip(".!?:;\"'")
        if cleaned in ReviewTone:
            return ReviewTone(cleaned)
        if cleaned in {"позитивный", "положительный", "pos"}:
            return ReviewTone.POSITIVE
        if cleaned in {"негативный", "отрицательный", "neg"}:
            return ReviewTone.NEGATIVE
        if cleaned in {"нейтральный", "neu"}:
            return ReviewTone.NEUTRAL
    return None


async def detect_tone_with_openai(review_text: str) -> ReviewTone:
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.responses.create(
        model=settings.openai_model,
        input=(
            "Определи общую тональность отзыва клиента с учетом контекста, иронии и смешанных эмоций. "
            "Ответь строго одним словом: positive, negative или neutral.\n\n"
            f"Отзыв:\n{review_text}"
        ),
    )
    tone = parse_tone_label(response.output_text or "")
    if tone is not None:
        return tone
    logger.warning("OpenAI returned unexpected tone label %r, using heuristic", response.output_text)
    return detect_tone_heuristic(review_text)


async def detect_tone(review_text: str) -> ReviewTone:
    if not settings.openai_api_key:
        logger.info("OPENAI_API_KEY is not set, using heuristic tone detection")
        return detect_tone_heuristic(review_text)

    try:
        return await detect_tone_with_openai(review_text)
    except Exception as exc:  # noqa: BLE001
        logger.exception("OpenAI tone detection failed, using heuristic: %s", exc)
        return detect_tone_heuristic(review_text)


def build_fallback_response(review_text: str) -> str:
    tone = detect_tone_heuristic(review_text)

    if tone == ReviewTone.NEGATIVE:
        return (
            "Нам жаль, что у вас остались негативные впечатления. "
            "Спасибо, что сообщили об этом. Пожалуйста, свяжитесь с нашей поддержкой, "
            "и мы постараемся помочь как можно быстрее."
        )

    if tone == ReviewTone.POSITIVE:
        return (
            "Спасибо за ваш отзыв и добрые слова. Нам очень приятно, "
            "что у вас остались положительные впечатления."
        )

    return (
        "Спасибо за ваш отзыв. Мы внимательно его изучили и учтем ваши замечания. "
        "Если захотите, можете поделиться деталями, чтобы мы смогли отреагировать точнее."
    )


async def generate_response(review_text: str) -> str:
    if not settings.openai_api_key:
        logger.info("OPENAI_API_KEY is not set, using fallback response generation")
        return build_fallback_response(review_text)

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    prompt = (
        "Ты помощник поддержки, который отвечает на отзывы и комментарии клиентов на русском языке. "
        "Нужно отвечать на каждый входящий текст: позитивный, негативный, нейтральный, короткий или эмоциональный. "
        "Сформируй естественный, вежливый и уместный ответ от лица компании. "
        "Если текст негативный, извинись и предложи помочь. "
        "Если текст позитивный, поблагодари. "
        "Если текст нейтральный, коротко отреагируй по существу без просьбы обязательно что-то уточнять. "
        "Не используй markdown, канцелярит, шаблонные фразы и подписи. "
        "Не повторяй отзыв дословно. "
        "Ответ должен быть на русском языке и не длиннее 3 предложений.\n\n"
        f"Отзыв: {review_text}"
    )

    try:
        response = await client.responses.create(
            model=settings.openai_model,
            input=prompt,
        )
        text = (response.output_text or "").strip()
        if text:
            return text
        logger.warning("OpenAI returned empty output_text, using fallback")
    except Exception as exc:  # noqa: BLE001
        logger.exception("OpenAI request failed, using fallback: %s", exc)

    return build_fallback_response(review_text)
