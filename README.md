# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

ФИО — Иванова Анна Сергеевна

Группа — Б01-000

Итоговый адаптер — [LoRA r=16 для Qwen3.5-0.8B](https://github.com/AlinaBakarova/Lora_tools/releases/download/hw03-v1/adapter.zip). Точность на dev — 78,67%. [Отчёт и разбор ошибок](report.md).

## Обучение

[Открыть train.ipynb в Google Colab](https://colab.research.google.com/github/AlinaBakarova/Lora_tools/blob/hw03-lora-tools/train.ipynb).
Выберите GPU T4 и нажмите «Среда выполнения → Выполнить всё» (`Ctrl+F9`).

Ноутбук установит зависимости, скачает [материалы ДЗ](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools), оценит базовую модель, обучит четыре адаптера и выберет лучший по точному совпадению на dev. Итоговый адаптер сохранится в `adapter/`. Последняя ячейка скачает `results.zip` с адаптером, замерами и ответами.

## Предсказания

Выполните из корня репозитория. Если запускали ноутбук, зависимости и данные уже есть. Для запуска без обучения скачайте адаптер и тестовые запросы.

```bash
python -m pip install -r requirements.txt
curl -fL https://github.com/AlinaBakarova/Lora_tools/releases/download/hw03-v1/adapter.zip -o adapter.zip
python -m zipfile -e adapter.zip .
mkdir -p data
curl -fL https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools/data/test_inputs.jsonl -o data/test_inputs.jsonl
```

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
```
