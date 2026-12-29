import os
import requests
import gradio as gr


API_URL = os.getenv(
    "API_URL",
    "https://bike-prediction-2.onrender.com"
)

def predict(year, month, day, hour, temperature, humidity, wind,
            visibility, dew, solar, rainfall, snowfall,
            season, holiday, functioning):
    payload = {
        "Year": int(year),
        "Month": int(month),
        "DayOfWeek": int(day),
        "Hour": int(hour),
        "Temperature(°C)": float(temperature),
        "Humidity(%)": int(humidity),
        "Wind speed (m/s)": float(wind),
        "Visibility (10m)": int(visibility),
        "Dew point temperature(°C)": float(dew),
        "Solar Radiation (MJ/m2)": float(solar),
        "Rainfall(mm)": float(rainfall),
        "Snowfall (cm)": float(snowfall),
        "Seasons": season,
        "Holiday": holiday,
        "Functioning Day": functioning
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        return (
            f"Predicted bike rentals: {result['predicted_bike_count']}\n"
            f"{result['message']}\n{result['note']}"
        )
    except requests.RequestException as exc:
        detail = ""
        if getattr(exc, "response", None) is not None:
            detail = f"\nServer response: {exc.response.text}"
        return f"API connection/prediction error: {exc}{detail}"

with gr.Blocks(title="Bike Rental Demand Prediction") as demo:
    gr.Markdown("# 🚲 Bike Rental Demand Prediction")
    gr.Markdown("Enter calendar and weather details to estimate hourly bike rentals.")
    with gr.Row():
        with gr.Column():
            year = gr.Number(value=2018, precision=0, label="Year")
            month = gr.Slider(1, 12, value=6, step=1, label="Month")
            day = gr.Slider(0, 6, value=2, step=1, label="Day of week (0=Monday)")
            hour = gr.Slider(0, 23, value=10, step=1, label="Hour")
            temperature = gr.Number(value=20, label="Temperature (°C)")
            humidity = gr.Slider(0, 100, value=50, step=1, label="Humidity (%)")
            wind = gr.Number(value=2, label="Wind speed (m/s)")
            visibility = gr.Number(value=1500, precision=0, label="Visibility (10m)")
        with gr.Column():
            dew = gr.Number(value=10, label="Dew point temperature (°C)")
            solar = gr.Number(value=1, label="Solar Radiation (MJ/m2)")
            rainfall = gr.Number(value=0, label="Rainfall (mm)")
            snowfall = gr.Number(value=0, label="Snowfall (cm)")
            season = gr.Dropdown(["Winter", "Spring", "Summer", "Autumn"], value="Summer", label="Season")
            holiday = gr.Dropdown(["Holiday", "No Holiday"], value="No Holiday", label="Holiday")
            functioning = gr.Dropdown(["Yes", "No"], value="Yes", label="Functioning Day")
    button = gr.Button("Predict Bike Rentals", variant="primary")
    output = gr.Textbox(label="Prediction result", lines=4)
    button.click(
        predict,
        inputs=[year, month, day, hour, temperature, humidity, wind,
                visibility, dew, solar, rainfall, snowfall,
                season, holiday, functioning],
        outputs=output
    )

if __name__ == "__main__":
    demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.getenv("PORT", "10000"))
)
