from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED_RATING_COLUMNS = ["user_id", "book_id", "rating"]
REQUIRED_BOOK_COLUMNS = ["book_id", "title"]
RATING_VALUES = [1, 2, 3, 4, 5]


def _check_columns(frame, required, file_name):
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"ستون‌های لازم در {file_name} پیدا نشدند: {', '.join(missing)}"
        )


def _describe_series(series):
    return {
        "تعداد": int(series.count()),
        "میانگین": float(series.mean()),
        "میانه": float(series.median()),
        "واریانس": float(series.var()),
        "انحراف معیار": float(series.std()),
        "کمینه": float(series.min()),
        "بیشینه": float(series.max()),
    }


def _write_report(project_root, metrics, rating_distribution, top_books, dtypes, missing_values, corr):
    most_common_rating = int(rating_distribution["count"].idxmax())
    most_common_count = int(rating_distribution.loc[most_common_rating, "count"])
    most_common_pct = most_common_count / metrics["valid_ratings"] * 100

    user_mean = metrics["user_activity_mean"]
    user_median = metrics["user_activity_median"]
    if user_mean > user_median:
        user_observation = (
            f"میانگین تعداد امتیاز هر کاربر ({user_mean:.2f}) از میانه "
            f"({user_median:.2f}) بیشتر است."
        )
        user_reason = "تعداد محدودی از کاربران امتیازهای بیشتری نسبت به بخش بزرگی از کاربران ثبت کرده‌اند."
        user_conclusion = "فعالیت کاربران نامتوازن است و برای توصیف کاربر معمولی، میانه معیار مناسبی است."
    else:
        user_observation = (
            f"میانگین تعداد امتیاز هر کاربر ({user_mean:.2f}) از میانه "
            f"({user_median:.2f}) بیشتر نیست."
        )
        user_reason = "میانگین و میانه نشان می‌دهند توزیع فعالیت کاربران به‌شدت به سمت مقادیر بزرگ کشیده نشده است."
        user_conclusion = "برای توصیف فعالیت کاربر معمولی می‌توان میانگین و میانه را در کنار هم بررسی کرد."

    if pd.isna(corr):
        corr_text = "قابل محاسبه نیست"
        corr_observation = "همبستگی خطی بین تعداد امتیازها و میانگین امتیاز کتاب محاسبه نشد."
        corr_reason = "یکی از متغیرها تغییرات کافی نداشته یا داده کافی برای محاسبه وجود نداشته است."
        corr_conclusion = "از این داده‌ها نمی‌توان درباره رابطه خطی این دو متغیر نتیجه‌گیری کرد."
    else:
        corr_text = f"{corr:.3f}"
        if corr > 0.1:
            relation = "مثبت"
        elif corr < -0.1:
            relation = "منفی"
        else:
            relation = "ضعیف یا نزدیک به صفر"
        corr_observation = f"ضریب همبستگی پیرسون بین تعداد امتیازها و میانگین امتیاز کتاب {corr:.3f} است."
        corr_reason = f"این مقدار نشان‌دهنده رابطه خطی {relation} در داده‌های بررسی‌شده است."
        corr_conclusion = "محبوبیت کتاب به‌تنهایی معیار کافی برای قضاوت درباره میانگین امتیاز آن نیست."

    top_book_lines = []
    for _, row in top_books.head(10).iterrows():
        title = str(row.get("title", "عنوان نامشخص")).replace("|", "\\|")
        author = str(row.get("authors", "")) if "authors" in row else ""
        top_book_lines.append(
            f"| {title} | {author} | {int(row['rating_count']):,} | {row['mean_rating']:.3f} |"
        )

    readme_interpretation = f"""<!-- EDA_INTERPRETATION_START -->
## تفسیر نمودارهای EDA (نتایج اجرای واقعی)

### ۱. توزیع امتیازها

- **مشاهده:** امتیاز {most_common_rating} با {most_common_count:,} رکورد، بیشترین فراوانی را دارد و {most_common_pct:.2f} درصد امتیازهای معتبر را تشکیل می‌دهد.
- **دلیل:** نمودار فراوانی، تعداد ثبت‌شده برای هر مقدار از ۱ تا ۵ را مقایسه می‌کند.
- **نتیجه:** مقدار غالب نشان می‌دهد کاربران بیشتر از چه امتیازی استفاده کرده‌اند؛ این موضوع به‌تنهایی به معنی خوب یا بد بودن همه کتاب‌ها نیست.

### ۲. تعداد امتیازهای هر کاربر

- **مشاهده:** {user_observation}
- **دلیل:** {user_reason}
- **نتیجه:** {user_conclusion}

### ۳. محبوبیت کتاب و میانگین امتیاز

- **مشاهده:** {corr_observation}
- **دلیل:** {corr_reason}
- **نتیجه:** {corr_conclusion}

<!-- EDA_INTERPRETATION_END -->"""
    readme_path = project_root / "README.md"
    if readme_path.exists():
        readme_text = readme_path.read_text(encoding="utf-8")
        start_marker = "<!-- EDA_INTERPRETATION_START -->"
        end_marker = "<!-- EDA_INTERPRETATION_END -->"
        if start_marker in readme_text and end_marker in readme_text:
            start_index = readme_text.index(start_marker)
            end_index = readme_text.index(end_marker) + len(end_marker)
            readme_text = readme_text[:start_index] + readme_interpretation + readme_text[end_index:]
        else:
            readme_text = readme_text.rstrip() + "\n\n" + readme_interpretation + "\n"
        readme_path.write_text(readme_text, encoding="utf-8")

    dtype_lines = "\n".join(
        f"| {row['file']} | {row['column']} | {row['dtype']} |"
        for _, row in dtypes.iterrows()
    )
    missing_lines = "\n".join(
        f"| {row['file']} | {row['column']} | {int(row['missing_count']):,} |"
        for _, row in missing_values[missing_values["missing_count"] > 0].iterrows()
    )
    if not missing_lines:
        missing_lines = "| هیچ مقدار گمشده‌ای ثبت نشد | - | 0 |"

    report = f"""# گزارش گام سوم آزمایشگاه هوش مصنوعی: تحلیل اکتشافی داده‌ها

## مشخصات

- **پروژه:** سیستم پیشنهاد کتاب
- **دانشجو:** علیرضا بهرامی
- **دیتاست:** Goodbooks-10k
- **منبع:** https://github.com/zygmuntz/goodbooks-10k
- **روش تحلیل:** استفاده از رکوردهای معتبر `ratings.csv` و اتصال به اطلاعات کتاب با `book_id`

## سؤال‌های تحلیلی

1. توزیع امتیازهای کاربران چگونه است و کدام امتیاز بیشترین فراوانی را دارد؟
2. تعداد امتیازهای ثبت‌شده برای هر کاربر چگونه توزیع شده است؟
3. آیا بین تعداد امتیازهای یک کتاب و میانگین امتیاز آن رابطه خطی دیده می‌شود؟

## کیفیت داده

| شاخص | مقدار |
|---|---:|
| تعداد ردیف‌های خام امتیاز | {metrics['raw_ratings']:,} |
| ردیف‌های دارای مقدار گمشده | {metrics['missing_rows']:,} |
| ردیف‌های دارای شناسه یا امتیاز نامعتبر | {metrics['invalid_rows']:,} |
| جفت‌های تکراری کاربر و کتاب | {metrics['duplicate_pairs']:,} |
| امتیازهای مربوط به شناسه کتاب ناموجود | {metrics['unknown_book_rows']:,} |
| امتیازهای معتبر مورد استفاده در تحلیل | {metrics['valid_ratings']:,} |
| کاربران دارای امتیاز معتبر | {metrics['users']:,} |
| کتاب‌های دارای امتیاز معتبر | {metrics['rated_books']:,} |
| ردیف‌های کتاب دارای حداقل یک مقدار گمشده | {metrics['books_missing_rows']:,} |

## مقادیر گمشده به تفکیک ستون

| فایل | ستون | تعداد مقدار گمشده |
|---|---|---:|
{missing_lines}

## نوع ستون‌ها

| فایل | ستون | نوع داده |
|---|---|---|
{dtype_lines}

## آمار توصیفی

| متغیر | میانگین | میانه | واریانس | انحراف معیار | کمینه | بیشینه |
|---|---:|---:|---:|---:|---:|---:|
| امتیاز | {metrics['rating_mean']:.3f} | {metrics['rating_median']:.3f} | {metrics['rating_variance']:.3f} | {metrics['rating_std']:.3f} | {metrics['rating_min']:.0f} | {metrics['rating_max']:.0f} |
| تعداد امتیاز هر کاربر | {metrics['user_activity_mean']:.3f} | {metrics['user_activity_median']:.3f} | {metrics['user_activity_variance']:.3f} | {metrics['user_activity_std']:.3f} | {metrics['user_activity_min']:.0f} | {metrics['user_activity_max']:.0f} |
| تعداد امتیاز هر کتاب | {metrics['book_activity_mean']:.3f} | {metrics['book_activity_median']:.3f} | {metrics['book_activity_variance']:.3f} | {metrics['book_activity_std']:.3f} | {metrics['book_activity_min']:.0f} | {metrics['book_activity_max']:.0f} |

## تفسیر نمودارها

### ۱. توزیع امتیازها

- **مشاهده:** امتیاز {most_common_rating} با {most_common_count:,} رکورد، بیشترین فراوانی را دارد و {most_common_pct:.2f} درصد امتیازهای معتبر را تشکیل می‌دهد.
- **دلیل:** نمودار فراوانی، تعداد ثبت‌شده برای هر مقدار از ۱ تا ۵ را مقایسه می‌کند.
- **نتیجه:** توزیع امتیازها متوازن یا نامتوازن بودن تمایل کاربران به امتیازهای مختلف را نشان می‌دهد؛ مقدار غالب به‌تنهایی به معنی خوب یا بد بودن همه کتاب‌ها نیست.

![توزیع امتیازها](reports/figures/rating_distribution.png)

### ۲. تعداد امتیازهای هر کاربر

- **مشاهده:** {user_observation}
- **دلیل:** {user_reason}
- **نتیجه:** {user_conclusion}

![توزیع فعالیت کاربران](reports/figures/user_activity_distribution.png)

### ۳. محبوبیت کتاب و میانگین امتیاز

- **مشاهده:** {corr_observation}
- **دلیل:** {corr_reason}
- **نتیجه:** {corr_conclusion}

![محبوبیت و میانگین امتیاز کتاب](reports/figures/book_popularity_vs_average_rating.png)

## ده کتاب با بیشترین تعداد امتیاز در فایل امتیازها

| عنوان | نویسنده | تعداد امتیاز | میانگین امتیاز |
|---|---|---:|---:|
{chr(10).join(top_book_lines)}

## جمع‌بندی

این تحلیل سه جنبه اصلی داده را بررسی می‌کند: توزیع امتیازها، میزان فعالیت کاربران و رابطه محبوبیت کتاب با میانگین امتیاز آن. برای نتیجه‌گیری درباره هر کتاب باید تعداد امتیازهای آن نیز در کنار میانگین امتیاز بررسی شود؛ زیرا میانگین کتابی با تعداد امتیاز کم می‌تواند ناپایدار باشد.

**توجه:** این گزارش به‌صورت خودکار از فایل‌های محلی دیتاست ساخته شده است. اعداد گزارش فقط پس از اجرای Notebook روی فایل‌های واقعی Goodbooks-10k معتبر هستند.
"""
    (project_root / "report_step3.md").write_text(report, encoding="utf-8")


def run_eda(project_root=None, show=True):
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    raw_dir = project_root / "data" / "raw"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    ratings_path = raw_dir / "ratings.csv"
    books_path = raw_dir / "books.csv"
    missing_files = [path.name for path in [ratings_path, books_path] if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "فایل‌های زیر در data/raw پیدا نشدند: " + ", ".join(missing_files)
            + "\nآن‌ها را از مخزن رسمی Goodbooks-10k دریافت کنید و در data/raw قرار دهید."
        )

    ratings_raw = pd.read_csv(ratings_path, low_memory=False)
    _check_columns(ratings_raw, REQUIRED_RATING_COLUMNS, "ratings.csv")
    raw_ratings = len(ratings_raw)

    ratings = ratings_raw[REQUIRED_RATING_COLUMNS].copy()
    for column in REQUIRED_RATING_COLUMNS:
        ratings[column] = pd.to_numeric(ratings[column], errors="coerce")

    missing_mask = ratings[REQUIRED_RATING_COLUMNS].isna().any(axis=1)
    missing_rows = int(missing_mask.sum())
    invalid_value_mask = (
        (ratings["user_id"] <= 0)
        | (ratings["book_id"] <= 0)
        | (ratings["user_id"] % 1 != 0)
        | (ratings["book_id"] % 1 != 0)
        | (~ratings["rating"].isin(RATING_VALUES))
    ) & ~missing_mask
    invalid_rows = int(invalid_value_mask.sum())
    ratings = ratings.loc[~(missing_mask | invalid_value_mask)].copy()
    ratings["user_id"] = ratings["user_id"].astype("int32")
    ratings["book_id"] = ratings["book_id"].astype("int32")
    ratings["rating"] = ratings["rating"].astype("int8")

    duplicate_pairs = int(ratings.duplicated(subset=["user_id", "book_id"]).sum())
    ratings = ratings.drop_duplicates(subset=["user_id", "book_id"], keep="first")
    if ratings.empty:
        raise ValueError("پس از بررسی کیفیت، هیچ امتیاز معتبری برای تحلیل باقی نماند.")

    books_raw = pd.read_csv(books_path, low_memory=False)
    _check_columns(books_raw, REQUIRED_BOOK_COLUMNS, "books.csv")
    books_data_columns = [column for column in books_raw.columns if not column.startswith("Unnamed:")]
    books_missing_rows = int(books_raw[books_data_columns].isna().any(axis=1).sum())
    book_columns = [column for column in ["book_id", "title", "authors"] if column in books_data_columns]
    books = books_raw[book_columns].copy()
    books["book_id"] = pd.to_numeric(books["book_id"], errors="coerce")
    books = books.dropna(subset=["book_id"]).copy()
    books["book_id"] = books["book_id"].astype("int32")
    books = books.drop_duplicates(subset=["book_id"], keep="first")
    books["title"] = books["title"].fillna("عنوان نامشخص")
    if "authors" in books.columns:
        books["authors"] = books["authors"].fillna("نویسنده نامشخص")

    known_book_ids = set(books["book_id"])
    unknown_book_rows = int((~ratings["book_id"].isin(known_book_ids)).sum())
    ratings = ratings[ratings["book_id"].isin(known_book_ids)].copy()
    if ratings.empty:
        raise ValueError("هیچ امتیاز معتبری با شناسه کتاب‌های فایل books.csv تطبیق نداشت.")

    rating_distribution = (
        ratings["rating"].value_counts().reindex(RATING_VALUES, fill_value=0)
        .rename_axis("rating").reset_index(name="count")
    )
    rating_distribution["percentage"] = (
        rating_distribution["count"] / len(ratings) * 100
    )
    rating_distribution.to_csv(reports_dir / "rating_distribution.csv", index=False)

    user_activity = ratings.groupby("user_id").size().rename("ratings_per_user")
    book_activity = ratings.groupby("book_id").agg(
        rating_count=("rating", "size"),
        mean_rating=("rating", "mean")
    )
    book_activity = book_activity.reset_index().merge(books, on="book_id", how="left")
    if "authors" not in book_activity.columns:
        book_activity["authors"] = ""
    top_books = book_activity.sort_values(
        ["rating_count", "mean_rating"], ascending=[False, False]
    ).head(10).copy()
    top_books.to_csv(reports_dir / "top_10_books.csv", index=False)

    rating_stats = _describe_series(ratings["rating"])
    user_stats = _describe_series(user_activity)
    book_stats = _describe_series(book_activity["rating_count"])
    if book_activity["rating_count"].nunique() > 1 and book_activity["mean_rating"].nunique() > 1:
        corr = book_activity["rating_count"].corr(book_activity["mean_rating"])
    else:
        corr = float("nan")

    metrics = {
        "raw_ratings": raw_ratings,
        "missing_rows": missing_rows,
        "books_missing_rows": books_missing_rows,
        "invalid_rows": invalid_rows,
        "duplicate_pairs": duplicate_pairs,
        "unknown_book_rows": unknown_book_rows,
        "valid_ratings": len(ratings),
        "users": ratings["user_id"].nunique(),
        "rated_books": ratings["book_id"].nunique(),
        "rating_mean": rating_stats["میانگین"],
        "rating_median": rating_stats["میانه"],
        "rating_variance": rating_stats["واریانس"],
        "rating_std": rating_stats["انحراف معیار"],
        "rating_min": rating_stats["کمینه"],
        "rating_max": rating_stats["بیشینه"],
        "user_activity_mean": user_stats["میانگین"],
        "user_activity_median": user_stats["میانه"],
        "user_activity_variance": user_stats["واریانس"],
        "user_activity_std": user_stats["انحراف معیار"],
        "user_activity_min": user_stats["کمینه"],
        "user_activity_max": user_stats["بیشینه"],
        "book_activity_mean": book_stats["میانگین"],
        "book_activity_median": book_stats["میانه"],
        "book_activity_variance": book_stats["واریانس"],
        "book_activity_std": book_stats["انحراف معیار"],
        "book_activity_min": book_stats["کمینه"],
        "book_activity_max": book_stats["بیشینه"],
    }

    dtypes = pd.DataFrame([
        {"file": file_name, "column": column, "dtype": str(dtype)}
        for file_name, frame in [("ratings.csv", ratings), ("books.csv", books)]
        for column, dtype in frame.dtypes.items()
    ])
    dtypes.to_csv(reports_dir / "data_types.csv", index=False)

    missing_values = pd.DataFrame([
        {"file": file_name, "column": column, "missing_count": int(frame[column].isna().sum())}
        for file_name, frame, columns in [
            ("ratings.csv", ratings_raw, REQUIRED_RATING_COLUMNS),
            ("books.csv", books_raw, books_data_columns),
        ]
        for column in columns
    ])
    missing_values.to_csv(reports_dir / "missing_values.csv", index=False)

    summary = pd.DataFrame([
        {"متغیر": "امتیاز", **rating_stats},
        {"متغیر": "تعداد امتیاز هر کاربر", **user_stats},
        {"متغیر": "تعداد امتیاز هر کتاب", **book_stats},
    ])
    summary.to_csv(reports_dir / "descriptive_statistics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rating_distribution["rating"].astype(str), rating_distribution["count"])
    ax.set_title("Distribution of User Ratings")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of ratings")
    fig.tight_layout()
    fig.savefig(figures_dir / "rating_distribution.png", dpi=160)
    if show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(user_activity, bins=30)
    ax.set_yscale("log")
    ax.set_title("Distribution of Ratings per User")
    ax.set_xlabel("Number of ratings per user")
    ax.set_ylabel("Number of users (log scale)")
    fig.tight_layout()
    fig.savefig(figures_dir / "user_activity_distribution.png", dpi=160)
    if show:
        plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(book_activity["rating_count"], book_activity["mean_rating"], s=12, alpha=0.55)
    ax.set_xscale("log")
    ax.set_ylim(1, 5)
    ax.set_title("Book Popularity vs. Mean User Rating")
    ax.set_xlabel("Number of ratings per book (log scale)")
    ax.set_ylabel("Mean user rating")
    fig.tight_layout()
    fig.savefig(figures_dir / "book_popularity_vs_average_rating.png", dpi=160)
    if show:
        plt.show()
    plt.close(fig)

    quality = pd.DataFrame([
        {"شاخص": "تعداد ردیف‌های خام", "مقدار": raw_ratings},
        {"شاخص": "ردیف‌های دارای مقدار گمشده در ratings.csv", "مقدار": missing_rows},
        {"شاخص": "ردیف‌های دارای مقدار گمشده در books.csv", "مقدار": books_missing_rows},
        {"شاخص": "ردیف‌های دارای شناسه یا امتیاز نامعتبر", "مقدار": invalid_rows},
        {"شاخص": "جفت‌های تکراری کاربر و کتاب", "مقدار": duplicate_pairs},
        {"شاخص": "امتیازهای دارای شناسه کتاب ناموجود", "مقدار": unknown_book_rows},
        {"شاخص": "امتیازهای معتبر مورد استفاده", "مقدار": len(ratings)},
        {"شاخص": "تعداد کاربران", "مقدار": ratings["user_id"].nunique()},
        {"شاخص": "تعداد کتاب‌های دارای امتیاز", "مقدار": ratings["book_id"].nunique()},
    ])
    quality.to_csv(reports_dir / "data_quality.csv", index=False)
    _write_report(
        project_root,
        metrics,
        rating_distribution.set_index("rating"),
        top_books,
        dtypes,
        missing_values,
        corr,
    )

    print("بررسی کیفیت داده:")
    print(quality.to_string(index=False))
    print("\nنوع ستون‌ها:")
    print(dtypes.to_string(index=False))
    print("\nآمار توصیفی:")
    print(summary.round(3).to_string(index=False))
    print(f"\nهمبستگی تعداد امتیازها و میانگین امتیاز کتاب: {corr:.3f}" if pd.notna(corr) else "\nهمبستگی قابل محاسبه نیست.")
    print(f"\nگزارش در {project_root / 'report_step3.md'} ذخیره شد.")
    print(f"نمودارها در {figures_dir} ذخیره شدند.")

    return {
        "metrics": metrics,
        "quality": quality,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "summary": summary,
        "rating_distribution": rating_distribution,
        "user_activity": user_activity,
        "book_activity": book_activity,
        "top_books": top_books,
        "correlation": corr,
    }


if __name__ == "__main__":
    run_eda(show=False)
