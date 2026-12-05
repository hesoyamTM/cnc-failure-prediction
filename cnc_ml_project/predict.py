import argparse
from pathlib import Path
import re
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import joblib
import pandas as pd

from ml import FORECAST_TIME, predict_machines
from prepare_data import clean_data, load_data

ROOT = Path(__file__).resolve().parent
WORD_NS = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
TIME_LABEL = re.compile(r'\b(?:момент|время)\s+прогноза\b', re.IGNORECASE)
DATE_TIME = re.compile(
    r'(?P<date>\d{2}\.\d{2}\.\d{4}|\d{4}-\d{2}-\d{2})[T\s]+'
    r'(?P<time>\d{1,2}:\d{2}(?::\d{2})?)\s*(?P<offset>Z|[+-]\d{2}:?\d{2})?'
)


def paragraph_text(paragraph: ElementTree.Element) -> str:
    return ''.join(node.text or '' for node in paragraph.iter(f'{WORD_NS}t'))


def read_assignment_time(path: Path) -> pd.Timestamp:
    """Read the labelled forecast time from the assignment, defaulting to Moscow time."""
    try:
        with ZipFile(path) as document:
            xml = ElementTree.fromstring(document.read('word/document.xml'))
    except (BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ValueError(f'Не удалось прочитать Word-задание: {path}') from exc

    records = [
        ' '.join(paragraph_text(p) for p in row.iter(f'{WORD_NS}p'))
        for row in xml.iter(f'{WORD_NS}tr')
    ]
    records.extend(paragraph_text(p) for p in xml.findall(f'./{WORD_NS}body/{WORD_NS}p'))

    times = set()
    for record in records:
        label = TIME_LABEL.search(record)
        if label is None:
            continue
        for match in DATE_TIME.finditer(record, label.end()):
            date = match['date']
            if '.' in date:
                day, month, year = date.split('.')
                date = f'{year}-{month}-{day}'
            when = pd.Timestamp(f'{date} {match["time"]}{match["offset"] or ""}')
            if when.tzinfo is None:
                when = when.tz_localize('Europe/Moscow')
            times.add(when)

    if not times:
        raise ValueError('В Word-задании не найдена дата в поле «Момент прогноза»')
    if len(times) != 1:
        raise ValueError('В Word-задании указаны разные моменты прогноза. Передайте нужную дату вручную.')
    return times.pop()


def main() -> None:
    parser = argparse.ArgumentParser(description='Прогноз риска отказа станков на 24 часа')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('when', nargs='?', help='Дата и время с часовым поясом')
    sources.add_argument('--assignment', type=Path, help='Word-задание с полем «Момент прогноза»')
    args = parser.parse_args()

    try:
        if args.assignment is not None:
            when = read_assignment_time(args.assignment)
        elif args.when is not None:
            when = pd.Timestamp(args.when)
        else:
            when = FORECAST_TIME
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if when.tzinfo is None:
        parser.error('Нужно время с часовым поясом, например +03:00')

    bundle = joblib.load(ROOT / 'models' / 'failure_model.joblib')
    a05, a08, a09 = clean_data(*load_data(ROOT / 'data' / 'raw'))
    forecast = predict_machines(bundle, a08, a09, a05, when)
    print(f'Момент прогноза: {when:%d.%m.%Y %H:%M %z}')
    print(forecast[['machine_id', 'failure_risk', 'prediction_status']].to_string(index=False))

    output = ROOT / 'results'
    output.mkdir(exist_ok=True)
    forecast.to_json(output / 'forecast.json', orient='records',
                     force_ascii=False, indent=2, date_format='iso')
    forecast.to_csv(output / 'forecast.csv', index=False, encoding='utf-8-sig')

if __name__ == '__main__':
    main()
