from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import streamlit as st


@dataclass(frozen=True)
class ContentTypeConfig:
    label: str
    supported_extensions: tuple[str, ...]
    model_family: str
    model_placeholder: str
    hints: tuple[str, ...]


CONTENT_TYPES: dict[str, ContentTypeConfig] = {
    "text": ContentTypeConfig(
        label="Текст",
        supported_extensions=("txt", "md", "pdf", "docx"),
        model_family="NLP (PyTorch)",
        model_placeholder="roberta-based ai-text-detector",
        hints=(
            "Лучше загружать документы с минимумом форматирования.",
            "Для MVP можно извлекать текст из PDF и DOCX на сервере.",
        ),
    ),
    "image": ContentTypeConfig(
        label="Изображение",
        supported_extensions=("jpg", "jpeg", "png", "webp"),
        model_family="CV (PyTorch)",
        model_placeholder="vit-based ai-image-detector",
        hints=(
            "На проде стоит нормализовать размер и цветовое пространство.",
            "Добавьте проверку на минимальное разрешение.",
        ),
    ),
    "audio": ContentTypeConfig(
        label="Аудио",
        supported_extensions=("wav", "mp3", "m4a"),
        model_family="Audio (PyTorch)",
        model_placeholder="wav2vec-like ai-audio-detector",
        hints=(
            "Рекомендуется конвертация в единый sample rate перед инференсом.",
            "Для длинных файлов используйте анализ чанками.",
        ),
    ),
    "video": ContentTypeConfig(
        label="Видео",
        supported_extensions=("mp4", "mov", "mkv"),
        model_family="Multimodal (PyTorch)",
        model_placeholder="video-transformer ai-video-detector",
        hints=(
            "Часто достаточно брать ключевые кадры и дорожку аудио.",
            "Для Streamlit Cloud держите лимиты на размер файла.",
        ),
    ),
}


def _init_page() -> None:
    st.set_page_config(
        page_title="AI Content Detector",
        page_icon="🧠",
        layout="wide",
    )


def _analyze_placeholder(file_name: str, file_bytes: bytes, content_key: str) -> dict[str, str | float]:
    extension = Path(file_name).suffix.lower().replace(".", "")
    size_kb = max(1, len(file_bytes) // 1024)

    cfg = CONTENT_TYPES[content_key]
    ext_match_bonus = 0.18 if extension in cfg.supported_extensions else -0.12

    # Confidence mock: bounded pseudo-score from file size + extension match.
    base = 0.52 + min(size_kb / 7000, 0.2) + ext_match_bonus
    confidence = round(max(0.05, min(base, 0.95)), 2)

    ai_probability = round(confidence * 100, 1)
    label = "Вероятно AI-generated" if ai_probability >= 50 else "Вероятно Human-made"

    explanation = (
        f"Анализ использует тип контента '{cfg.label}', размер файла (~{size_kb} KB) "
        f"и проверку расширения '.{extension or 'unknown'}'. "
        "В этом блоке отображается краткая интерпретация признаков, "
        "которые повлияли на решение."
    )

    return {
        "label": label,
        "ai_probability": ai_probability,
        "confidence": confidence,
        "explanation": explanation,
        "model": cfg.model_placeholder,
    }


def _accept_types(config: ContentTypeConfig) -> list[str]:
    return list(config.supported_extensions)


def main() -> None:
    _init_page()
    st.title("AI Content Detector")
    st.caption(
        "Выбор типа контента, валидация формата, результат с уверенностью и объяснением."
    )

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.subheader("Setup analysis:")

        content_key = st.selectbox(
            "Тип контента",
            options=list(CONTENT_TYPES.keys()),
            format_func=lambda key: CONTENT_TYPES[key].label,
        )
        config = CONTENT_TYPES[content_key]

        st.markdown("**Ожидаемые форматы**")
        st.write(", ".join(f".{ext}" for ext in config.supported_extensions))

        st.markdown("**Планируемая модель**")
        st.write(f"- Семейство: `{config.model_family}`")
        st.write(f"- ID/алиас: `{config.model_placeholder}`")

        st.markdown("**Технические заметки**")
        for hint in config.hints:
            st.write(f"- {hint}")

        uploaded_file = st.file_uploader(
            "Загрузите файл",
            type=_accept_types(config),
            help="Список расширений зависит от выбранного типа контента.",
        )

    with right:
        st.subheader("Results:")

        if uploaded_file is None:
            st.info("Загрузите файл слева, чтобы увидеть результат анализа.")
            return

        raw = uploaded_file.read()
        result = _analyze_placeholder(uploaded_file.name, raw, content_key)

        m1, m2 = st.columns(2)
        with m1:
            st.metric("AI probability", f"{result['ai_probability']}%")

        with m2:
            st.metric("Confidence", f"{int(float(result['confidence']) * 100)}%")

        st.markdown("### Итог")
        st.success(str(result["label"]))

        st.markdown("### Почему принято такое решение")
        st.write(result["explanation"])


if __name__ == "__main__":
    main()
