from flask import Flask, render_template, request, redirect, url_for, flash, send_file, session, jsonify
import pandas as pd
import numpy as np
import os
from io import BytesIO
import plotly.express as px
import plotly
import json
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from fpdf import FPDF  # For PDF generation
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score

app = Flask(__name__)
app.secret_key = 'mydefaultsecretkey'

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

data = pd.DataFrame()
chart_types = ["Bar", "Line", "Pie", "Scatter", "Histogram", "Box", "Heatmap"]

users = {} 


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            flash("Login required!", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        if email in users:
            flash("Email already registered!", "danger")
            return redirect(url_for("signup"))
        users[email] = generate_password_hash(password)
        flash("Signup successful! Please login.", "success")
        return redirect(url_for("login"))
    return render_template("signup.html")

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']
        if email in users and check_password_hash(users[email], password):
            session['user'] = email
            flash(f"Welcome {email}!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid credentials!", "danger")
    return render_template("login.html")

@app.route('/logout')
def logout():
    session.pop("user", None)
    flash("Logged out successfully!", "success")
    return redirect(url_for("login"))

@app.route('/')
def home():
    return redirect(url_for("dashboard"))


@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    global data
    table = None
    stats = None
    columns = list(data.columns) if not data.empty else None
    insights = None


    if request.method == 'POST' and 'datafile' in request.files:
        f = request.files['datafile']
        try:
            if f.filename.endswith(".csv"):
                data = pd.read_csv(f)
            else:
                data = pd.read_excel(f)
            flash("File uploaded successfully!", "success")
            return redirect(url_for("dashboard"))
        except Exception as e:
            flash(f"Upload error: {e}", "danger")

    if not data.empty:
        table = data.head(10).to_html(classes="table table-bordered", index=False)
        stats = data.describe(include="all").to_html(classes="table table-bordered")
        insights = generate_insights(data)

    return render_template("dashboard.html",
                           table=table,
                           stats=stats,
                           columns=columns,
                           chart_types=chart_types,
                           insights=insights)


def generate_insights(df):
    insights = []
    missing = df.isna().sum()
    for col, val in missing.items():
        if val > 0:
            insights.append(f"Column '{col}' has {val} missing values.")

    cat_cols = df.select_dtypes(include='object').columns
    for col in cat_cols:
        top_val = df[col].mode().iloc[0]
        insights.append(f"Most frequent value in '{col}' is '{top_val}'.")

    nums = df.select_dtypes(include=np.number)
    if not nums.empty:
        corr = nums.corr().abs()
        for col in corr.columns:
            high_corr = corr[col][(corr[col] > 0.7) & (corr[col] < 1.0)]
            for c, val in high_corr.items():
                insights.append(f"High correlation between '{col}' and '{c}': {val:.2f}")
        for col in nums.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            outliers = df[(df[col] < q1 - 1.5*iqr) | (df[col] > q3 + 1.5*iqr)]
            if not outliers.empty:
                insights.append(f"Column '{col}' has {outliers.shape[0]} outliers.")

    return insights if insights else ["No significant insights detected."]


@app.route('/api/chart', methods=['POST'])
@login_required
def api_chart():
    global data
    if data.empty:
        return jsonify({"error": "No data available"})

    cols = request.form.getlist("column")
    ctype = request.form.get("chart_type")

    try:
        df = data.copy()

        if ctype in ["Bar", "Line", "Pie"]:
            df_plot = df[cols[0]].value_counts().reset_index()
            df_plot.columns = ["category", "count"]

            if ctype == "Bar":
                fig = px.bar(df_plot, x="category", y="count", text='count', color='category')
            elif ctype == "Line":
                fig = px.line(df_plot, x="category", y="count", markers=True)
            else:  # Pie
                fig = px.pie(df_plot, names="category", values="count", hole=0.3)

        elif ctype == "Scatter":
            if len(cols) < 2:
                return jsonify({"error": "Select at least 2 numeric columns for scatter"})
            fig = px.scatter(df, x=cols[0], y=cols[1], color=cols[0])

        elif ctype == "Histogram":
            fig = px.histogram(df, x=cols[0], nbins=20, marginal="box")

        elif ctype == "Box":
            fig = px.box(df, y=cols[0], points="all")

        elif ctype == "Heatmap":
            corr = df.corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=True)

        else:
            return jsonify({"error": "Invalid chart type"})

        return jsonify(json.loads(json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)))

    except Exception as e:
        return jsonify({"error": str(e)})


@app.route('/dashboard/filter', methods=['POST'])
@login_required
def filter_data():
    global data
    df = data.copy()

    col = request.form.get("filter_column")
    val = request.form.get("filter_value")
    q = request.form.get("query_string")
    global_s = request.form.get("global_search")

    if col and val:
        df = df[df[col].astype(str).str.contains(val, case=False)]

    if global_s:
        df = df[df.apply(lambda r: r.astype(str).str.contains(global_s, case=False).any(), axis=1)]

    if q:
        try:
            df = df.query(q)
        except Exception as e:
            flash(f"Query Error: {e}", "danger")

    table = df.head(10).to_html(classes="table table-bordered", index=False)
    stats = df.describe(include="all").to_html(classes="table table-bordered")
    insights = generate_insights(df)

    return render_template("dashboard.html",
                           table=table,
                           stats=stats,
                           columns=list(data.columns),
                           chart_types=chart_types,
                           insights=insights)

@app.route('/dashboard/refine', methods=['POST'])
@login_required
def refine_data():
    global data
    action = request.form.get('na_action')
    dup = request.form.get('drop_duplicates')

    if action == "drop":
        data.dropna(inplace=True)
    elif action == "fill_mean":
        data.fillna(data.mean(numeric_only=True), inplace=True)
    elif action == "fill_median":
        data.fillna(data.median(numeric_only=True), inplace=True)

    if dup == "yes":
        data.drop_duplicates(inplace=True)

    flash("Data refinement applied!", "success")
    return redirect(url_for("dashboard"))


@app.route('/dashboard/download/pdf')
@login_required
def download_pdf():
    global data
    if data.empty:
        flash("No data to download", "warning")
        return redirect(url_for("dashboard"))

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Data Dashboard Report", ln=True, align="C")

    pdf.set_font("Arial", "", 12)
    pdf.ln(10)
    pdf.cell(0, 10, "First 10 rows of data:", ln=True)
    pdf.ln(5)

   
    table_str = data.head(10).to_string(index=False)
    for line in table_str.split("\n"):
        pdf.multi_cell(0, 6, line)

    buf = BytesIO()
    pdf.output(buf)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="report.pdf")


@app.route('/dashboard/ai_insights')
@login_required
def ai_insights():
    global data
    if data.empty:
        return "No data available for AI insights."

   
    summary = []
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]):
            summary.append(f"{col}: Mean={data[col].mean():.2f}, Median={data[col].median():.2f}, Std={data[col].std():.2f}")
        else:
            top_val = data[col].mode().iloc[0]
            summary.append(f"{col}: Most frequent='{top_val}'")

    return "<br>".join(summary)


@app.route('/dashboard/predict', methods=['POST'])
@login_required
def predictive_model():
    global data
    target = request.form.get("target_column")
    model_type = request.form.get("model_type")

    if data.empty or target not in data.columns:
        return "Invalid target or no data available."

    df = data.dropna()
    X = df.drop(columns=[target])
    y = df[target]

    # Only numeric features for simplicity
    X = X.select_dtypes(include=np.number)
    if X.empty:
        return "No numeric features available for modeling."

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_type == "regression":
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        return f"Regression Model Trained.<br>Mean Squared Error: {mse:.2f}"

    else:  # classification
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        return f"Classification Model Trained.<br>Accuracy: {acc*100:.2f}%"


@app.route('/dashboard/download/<filetype>')
@login_required
def download_file(filetype):
    global data
    if data.empty:
        flash("No data to download", "warning")
        return redirect(url_for("dashboard"))

    buf = BytesIO()
    if filetype == "csv":
        data.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name="data.csv")
    elif filetype == "xlsx":
        data.to_excel(buf, index=False)
        buf.seek(0)
        return send_file(buf, as_attachment=True, download_name="data.xlsx")
    elif filetype == "pdf":
        return redirect(url_for("download_pdf"))

    flash("Invalid format", "danger")
    return redirect(url_for("dashboard"))

if __name__ == "__main__":
    app.run(debug=True)
