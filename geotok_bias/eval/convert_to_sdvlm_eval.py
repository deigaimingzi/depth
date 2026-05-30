import argparse
import json
import os


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_path", required=True)
    parser.add_argument("--out_path", required=True)
    parser.add_argument("--prediction_key", default="answer")
    args = parser.parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted = []
    for item in data:
        converted_item = {
            "question_id": item.get("question_id", item.get("row_idx")),
            "question": item["question"],
            "gt_answer": item.get("answer", ""),
            "category": item.get("category", "unknown"),
            "row_idx": item.get("row_idx"),
        }
        converted_item[args.prediction_key] = item["prediction"]
        if args.prediction_key != "answer":
            converted_item["answer"] = item["prediction"]
        converted.append(converted_item)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    print(f"Saved converted file to {args.out_path}")


if __name__ == "__main__":
    main()
