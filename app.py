import math
import pickle

import numpy as np
import pandas as pd
from flask import Flask, current_app, flash, redirect, render_template, request, url_for

from utils import get_description, get_phenotype_description


def create_app(config_class="config.DevelopmentConfig"):
    """Create and configure an instance of the Flask application."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(config_class)

    @app.route("/")
    def home():
        # Renders the input form
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            weight = float(request.form["weight"])
            ftp = float(request.form["ftp"])
            vo2 = float(request.form["vo2"])
            pwr_5s = float(request.form["pwr_5s"])
            pwr_1m = float(request.form["pwr_1m"])
            pwr_5m = float(request.form["pwr_5m"])

            # 1. Validation Logic
            if weight <= 20 or weight > 150:
                flash(
                    "Weight must be a realistic human value (between 20kg and 150kg).",
                    "error",
                )
                return redirect(url_for("home", tab="Category"))
            if any(p < 0 for p in [ftp, vo2, pwr_5s, pwr_1m, pwr_5m]):
                flash("Power and VO2 values cannot be negative.", "error")
                return redirect(url_for("home", tab="Category"))

            # 2. Make Prediction
            input_data = pd.DataFrame(
                [[weight, ftp, vo2, pwr_5s, pwr_1m, pwr_5m]],
                columns=[
                    "weightkg",
                    "ftp_watts",
                    "vo2_max",
                    "pwr_5s",
                    "pwr_1m",
                    "pwr_5m",
                ],
            )
            result_str = current_app.config["CATEGORY_MODEL"].predict(input_data)[0]
            description = get_description(result_str)

            # 3. ANALYTICS CALCULATIONS
            user_wkg = ftp / weight

            # Determine the gap to the next category
            next_cat = "Cat 1"  # Default
            gap = 0
            if "Cat 2" in result_str:
                next_cat = "Cat 1"
                gap = 4.5 - user_wkg
            elif "Cat 3" in result_str:
                next_cat = "Cat 2"
                gap = 3.9 - user_wkg
            elif "Cat 4" in result_str:
                next_cat = "Cat 3"
                gap = 3.2 - user_wkg
            elif "Cat 5" in result_str:
                next_cat = "Cat 4"
                gap = 2.5 - user_wkg

            # Generate Insights Text
            if gap > 0:
                insight_text = f"Your primary performance metric is {user_wkg:.2f} W/kg. You need to gain approximately {gap:.2f} W/kg to be competitive in {next_cat}. You can achieve this by increasing your FTP by {round(gap * weight)} watts, or by safely reducing body mass."
            else:
                insight_text = f"Your primary performance metric is {user_wkg:.2f} W/kg. You are currently at the elite peak of the amateur tier!"

            # Pass all this data to the template
            return render_template(
                "result_category.html",
                predicted_category=result_str,
                description=description,
                user_wkg=round(user_wkg, 2),
                insight_text=insight_text,
                pwr_5s=pwr_5s,
                pwr_1m=pwr_1m,
                pwr_5m=pwr_5m,
                ftp=ftp,
            )

        except ValueError:
            flash("Please ensure all fields contain valid numbers.", "error")
            return redirect(url_for("home", tab="Category"))

    # --- Route 2: Phenotype ---
    @app.route("/predict_phenotype", methods=["POST"])
    def predict_phenotype():
        try:
            pwr_5s = float(request.form["pwr_5s"])
            pwr_1m = float(request.form["pwr_1m"])
            pwr_5m = float(request.form["pwr_5m"])
            pwr_20m = float(request.form["pwr_20m"])

            # VALIDATION LOGIC
            if any(p <= 0 for p in [pwr_5s, pwr_1m, pwr_5m, pwr_20m]):
                flash(
                    "All power values must be greater than 0 to calculate accurate ratios.",
                    "error",
                )
                return redirect(url_for("home", tab="Phenotype"))

            sprint_ratio = pwr_5s / pwr_20m
            anaerobic_ratio = pwr_1m / pwr_20m
            vo2_ratio = pwr_5m / pwr_20m

            input_data = pd.DataFrame(
                [[sprint_ratio, anaerobic_ratio, vo2_ratio]],
                columns=["sprint_ratio", "anaerobic_ratio", "vo2_ratio"],
            )
            scaled_data = current_app.config["PHENOTYPE_SCALER"].transform(input_data)
            cluster_id = current_app.config["PHENOTYPE_MODEL"].predict(scaled_data)[0]
            predicted_type = current_app.config["PHENOTYPE_LABEL_MAP"][cluster_id]

            # Format the ratios for the frontend display
            formatted_ratios = {
                "sprint": round(sprint_ratio, 2),
                "anaerobic": round(anaerobic_ratio, 2),
                "vo2": round(vo2_ratio, 2),
            }

            return render_template(
                "result_phenotype.html",
                phenotype=predicted_type,
                description=get_phenotype_description(predicted_type),
                pwr_5s=pwr_5s,
                pwr_1m=pwr_1m,
                pwr_5m=pwr_5m,
                pwr_20m=pwr_20m,
                ratios=formatted_ratios,
            )

        except ValueError:
            flash("Please enter valid numbers for your power curve.", "error")
            return redirect(url_for("home", tab="Phenotype"))

    # --- Route 3: Percentile Ranker ---
    @app.route("/rank_percentile", methods=["POST"])
    def rank_percentile():
        try:
            age = int(request.form["age"])
            gender = request.form["gender"]
            weight = float(request.form["weight"])
            ftp = float(request.form["ftp"])

            # VALIDATION LOGIC
            if age < 18 or age > 99:
                flash(
                    "Age must be between 18 and 99. We do not have sufficient data for youth categories.",
                    "error",
                )
                return redirect(url_for("home", tab="Ranker"))
            if weight <= 20 or ftp < 0:
                flash("Weight and FTP must be valid positive numbers.", "error")
                return redirect(url_for("home", tab="Ranker"))

            user_wkg = ftp / weight

            # Determine Age Group
            if age <= 24:
                age_group = "18-24"
            elif age <= 34:
                age_group = "25-34"
            elif age <= 44:
                age_group = "35-44"
            elif age <= 54:
                age_group = "45-54"
            elif age <= 64:
                age_group = "55-64"
            else:
                age_group = "65+"

            peer_group = current_app.config["RANKER_DF"][
                (current_app.config["RANKER_DF"]["gender"] == gender)
                & (current_app.config["RANKER_DF"]["age_group"] == age_group)
            ]

            if len(peer_group) < 10:
                flash(
                    "Not enough data for this specific age/gender demographic to calculate a valid percentile.",
                    "error",
                )
                return redirect(url_for("home", tab="Ranker"))

            percentile = (peer_group["wkg"] < user_wkg).mean() * 100

            peer_wkg_data = peer_group["wkg"].dropna()

            q_low = peer_wkg_data.quantile(0.01)
            q_hi = peer_wkg_data.quantile(0.99)
            visual_data = peer_wkg_data[
                (peer_wkg_data >= q_low) & (peer_wkg_data <= q_hi)
            ]

            counts, bin_edges = np.histogram(visual_data, bins=15)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

            hist_labels = [round(b, 2) for b in bin_centers]
            hist_data = counts.tolist()

            user_bin_index = (np.abs(np.array(bin_centers) - user_wkg)).argmin()

            return render_template(
                "result_ranker.html",
                percentile=f"{percentile:.1f}",
                demographic=f"{'Male' if gender == 'M' else 'Female'}s {age_group}",
                user_wkg=f"{user_wkg:.2f}",
                hist_labels=hist_labels,
                hist_data=hist_data,
                user_bin_index=int(user_bin_index),
            )

        except ValueError:
            flash("Invalid input. Please ensure fields contain numbers.", "error")
            return redirect(url_for("home", tab="Ranker"))

    # --- Route 4: Difficulty Estimator ---
    @app.route("/estimate_difficulty", methods=["POST"])
    def estimate_difficulty():
        try:
            ftp = float(request.form["ftp"])
            distance = float(request.form["distance"])
            elevation = float(request.form["elevation"])

            # VALIDATION LOGIC
            if ftp <= 0:
                flash("FTP must be greater than 0.", "error")
                return redirect(url_for("home", tab="Difficulty"))
            if distance <= 0:
                flash("Distance must be greater than 0km.", "error")
                return redirect(url_for("home", tab="Difficulty"))
            if elevation < 0:
                flash("Elevation gain cannot be negative.", "error")
                return redirect(url_for("home", tab="Difficulty"))

            # 1. Base Prediction
            input_data = pd.DataFrame(
                [[ftp, distance, elevation]],
                columns=["ftp", "total_distance", "elevation_gain"],
            )
            predicted_speed = current_app.config["DIFFICULTY_MODEL"].predict(
                input_data
            )[0]

            elevations = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000]

            if elevation not in elevations:
                elevations.append(elevation)
                elevations.sort()

            curve_df = pd.DataFrame(
                {
                    "ftp": [ftp] * len(elevations),
                    "total_distance": [distance] * len(elevations),
                    "elevation_gain": elevations,
                }
            )

            curve_speeds = current_app.config["DIFFICULTY_MODEL"].predict(curve_df)

            elevations_list = [int(e) for e in elevations]
            speeds_list = [round(s, 1) for s in curve_speeds]

            time_in_hours = distance / predicted_speed
            hours = math.floor(time_in_hours)
            minutes = round((time_in_hours - hours) * 60)

            gradient = (elevation / (distance * 1000)) * 100
            if gradient > 1.5:
                route_type = "Mountainous"
                advice = "This is a heavy climbing route. Pace your efforts on the ascents and ensure you carry enough carbohydrates."
            elif gradient > 0.8:
                route_type = "Rolling / Hilly"
                advice = "Punchy terrain. Momentum is your friend here, but keep an eye on your heart rate over the short climbs."
            else:
                route_type = "Flat / Fast"
                advice = "Aerodynamics matter most here. Get low and try to hold a steady, uninterrupted rhythm."

            return render_template(
                "result_difficulty.html",
                speed=f"{predicted_speed:.1f}",
                time_str=f"{hours}h {minutes}m",
                route_type=route_type,
                advice=advice,
                ftp=ftp,
                distance=distance,
                elevation=elevation,
                curve_elevations=elevations_list,
                curve_speeds=speeds_list,
            )

        except ValueError:
            flash("Please enter valid numbers for the route parameters.", "error")
            return redirect(url_for("home", tab="Difficulty"))

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=8080, debug=True)
