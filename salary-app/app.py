from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd


app = Flask(__name__)

# Load model once at startup for faster predictions.
model = joblib.load("salary_model.pkl")

FEATURE_COLUMNS = [
    "job_title",
    "experience_years",
    "education_level",
    "skills_count",
    "industry",
    "company_size",
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or {}

        base_row = {
            "job_title": payload.get("job_title", ""),
            "experience_years": float(payload.get("experience_years", 0)),
            "education_level": payload.get("education_level", ""),
            "skills_count": float(payload.get("skills_count", 0)),
            "industry": payload.get("industry", ""),
            "company_size": payload.get("company_size", ""),
        }

        base_df = pd.DataFrame([base_row], columns=FEATURE_COLUMNS)
        base_prediction = float(model.predict(base_df)[0])

        # Graph 1: Future Trajectory (experience from 1 to 15)
        future_years = list(range(1, 16))
        future_salaries = []
        for year in future_years:
            row = dict(base_row)
            row["experience_years"] = float(year)
            pred = float(model.predict(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0])
            future_salaries.append(round(pred, 2))

        # Graph 2: Skills Impact (skills from 1 to 10)
        skill_levels = list(range(1, 11))
        skills_salaries = []
        for count in skill_levels:
            row = dict(base_row)
            row["skills_count"] = float(count)
            pred = float(model.predict(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0])
            skills_salaries.append(round(pred, 2))

        # Graph 3: Industry Pivot (fixed industry comparison set)
        industry_options = ["Technology", "Finance", "Healthcare", "Retail", "Manufacturing"]
        industry_salaries = []
        for industry_name in industry_options:
            row = dict(base_row)
            row["industry"] = industry_name
            pred = float(model.predict(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0])
            industry_salaries.append(round(pred, 2))

        # Graph 4: Education Premium (fixed education comparison set)
        education_levels = ["High School", "Bachelor", "Master", "PhD"]
        education_salaries = []
        for education_name in education_levels:
            row = dict(base_row)
            row["education_level"] = education_name
            pred = float(model.predict(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0])
            education_salaries.append(round(pred, 2))

        # Hybrid Insight 1: incremental value of +1 skill
        skill_bump_row = dict(base_row)
        skill_bump_row["skills_count"] = float(base_row["skills_count"] + 1)
        skill_bump_prediction = float(
            model.predict(pd.DataFrame([skill_bump_row], columns=FEATURE_COLUMNS))[0]
        )
        skill_value_delta = skill_bump_prediction - base_prediction
        skill_value = f"{'+' if skill_value_delta >= 0 else '-'}${abs(skill_value_delta):,.0f}/skill"

        # Hybrid Insight 2: highest-paying industry for same profile
        top_industry = industry_options[0]
        top_industry_salary = float("-inf")
        for industry_name in industry_options:
            row = dict(base_row)
            row["industry"] = industry_name
            pred = float(model.predict(pd.DataFrame([row], columns=FEATURE_COLUMNS))[0])
            if pred > top_industry_salary:
                top_industry_salary = pred
                top_industry = industry_name

        return jsonify(
            {
                "prediction": "${:,.0f}".format(base_prediction),
                "prediction_value": round(base_prediction, 2),
                "skill_value": skill_value,
                "top_industry": top_industry,
                "education_data": education_salaries,
                "charts": {
                    "future_trajectory": {
                        "labels": future_years,
                        "values": future_salaries,
                    },
                    "skills_impact": {
                        "labels": skill_levels,
                        "values": skills_salaries,
                    },
                    "industry_comparison": {
                        "labels": industry_options,
                        "values": industry_salaries,
                    },
                },
            }
        )
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid input data. Please check numeric fields."}), 400
    except Exception:
        return jsonify({"error": "Prediction failed. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True)
