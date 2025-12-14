from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import io
import json
#test
app = FastAPI()

# =====================
# CORS CONFIG
# =====================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # boleh dari mana saja (dev mode)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "Backend Data Science OK"}

# @app.post("/upload")
# async def upload_csv(file: UploadFile = File(...)):
#     df = pd.read_csv(file.file, sep=None, engine="python")

#     return {
#         "columns": df.columns.tolist(),
#         "data": df.head(50).to_dict(orient="records")
#     }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = file.filename.lower()
    content = await file.read()

    try:
        # ======================
        # CSV
        # ======================
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))

        # ======================
        # EXCEL
        # ======================
        elif filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(content))

        # ======================
        # JSON (SMART HANDLING)
        # ======================
        elif filename.endswith(".json"):
            raw = json.loads(content)

            # CASE 1: list of dicts
            if isinstance(raw, list):
                df = pd.DataFrame(raw)

            # CASE 2: dict of dicts (NAME AS KEY)
            elif isinstance(raw, dict):
                df = pd.DataFrame.from_dict(raw, orient="index")
                df.reset_index(inplace=True)
                df.rename(columns={"index": "Name"}, inplace=True)

            else:
                raise ValueError("Format JSON tidak dikenali")

        else:
            raise HTTPException(
                status_code=400,
                detail="Format file tidak didukung"
            )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "columns": df.columns.tolist(),
        "data": df.fillna("").to_dict(orient="records")
    }


class InsightRequest(BaseModel):
    x: list
    y: list
    x_name: str
    y_name: str

@app.post("/insight")
def generate_insight(data: InsightRequest):
    x = data.x
    y = np.array(data.y, dtype=float)

    # Pair & sort by X (jika numerik)
    try:
        paired = sorted(zip(map(float, x), y))
        x_sorted, y_sorted = zip(*paired)
        x_sorted = list(x_sorted)
        y_sorted = np.array(y_sorted)
        x_type = "numeric"
    except:
        x_sorted = x
        y_sorted = y
        x_type = "categorical"

    avg = y_sorted.mean()
    max_val = y_sorted.max()
    min_val = y_sorted.min()
    max_index = y_sorted.argmax()

    # Trend pakai linear regression sederhana
    if len(y_sorted) > 1:
        slope = np.polyfit(range(len(y_sorted)), y_sorted, 1)[0]
        if slope > 0:
            trend = "meningkat"
        elif slope < 0:
            trend = "menurun"
        else:
            trend = "stabil"
    else:
        trend = "tidak cukup data"

    insight = [
        f"Rata-rata {data.y_name} adalah {avg:.2f}",
        f"Nilai tertinggi {data.y_name} sebesar {max_val:.2f} pada {data.x_name} = {x_sorted[max_index]}",
        f"Tren {data.y_name} cenderung {trend}",
        f"Rentang nilai berada antara {min_val:.2f} hingga {max_val:.2f}"
    ]

    return {
        "x_type": x_type,
        "insights": insight
    }
