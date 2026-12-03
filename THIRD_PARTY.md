# Сторонние материалы и условия использования

## Материалы в репозитории

В репозитории размещены исследовательский код, статья и сводные показатели. В `src/qa_protocol.py` адаптирована рубрика оценки вопросов `multi-session` из LongMemEval. Уведомление об авторских правах Di Wu и текст лицензии MIT сохранены. [Исходная рубрика LongMemEval](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py) · [Уведомление и лицензия MIT](licenses/LongMemEval-MIT.txt)

Для авторского кода и статьи действует обычный режим авторского права. Открытая лицензия проекта автором не объявлена. [Справка GitHub о лицензировании](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

## Зависимости экспериментов

| Материал | Использование | Условия у источника |
| --- | --- | --- |
| LongMemEval-cleaned M и S | Истории диалогов, эталонные ответы и разметка | MIT в [карточке датасета](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main) |
| BGE-small-en-v1.5 | Эмбеддинги для поиска | MIT в [карточке BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Qwen3-4B-Instruct-2507 | Токенизатор для подсчёта бюджета | Apache-2.0 в [карточке Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Qwen3-8B-MLX-4bit | Генерация ответов | Apache-2.0 в [карточке Qwen3-8B MLX](https://huggingface.co/Qwen/Qwen3-8B-MLX-4bit) |
| Gemma 3 Text 4B IT 4bit | Автоматическая оценка ответов | [Gemma Terms of Use](https://gemma.ai/resources/terms/), включая условия распространения весов в § 3.1. [Карточка Gemma 3 MLX](https://huggingface.co/mlx-community/gemma-3-text-4b-it-4bit) |

Скрипты загружают данные и модели из указанных источников. Ревизии зафиксированы в коде. Исходные диалоги, веса, сохранённые контексты, ответы моделей, разметка по отдельным вопросам и логи прогонов хранятся локально. Публичные таблицы содержат агрегаты.

При повторном использовании датасета цитируйте работу Di Wu и соавторов *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*. [Статья LongMemEval](https://arxiv.org/abs/2410.10813)
