from flask import Flask, request, Response
from flask_cors import CORS
import os, shutil, zipfile, subprocess
import io
import logging

app = Flask(__name__)
CORS(app)

# --- Helper functions ---

def zip_directory(path, zip_handler):
    """Add all files in 'path' into zip_handler preserving relative paths."""
    for root, dirs, files in os.walk(path):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, path)
            zip_handler.write(full_path, arcname=rel_path)

def cleanup(paths):
    """Delete files or directories."""
    for p in paths:
        if os.path.exists(p):
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)

def extract_zip_to_folder(zip_file, folder):
    """Extract all files from a zip directly into the target folder (no nested root folders)."""
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        for member in zip_ref.namelist():
            # Avoid nested root folder
            filename = os.path.basename(member)
            if filename:
                source = zip_ref.open(member)
                target_path = os.path.join(folder, filename)
                with open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)

# --- API Endpoints ---

@app.route('/api/process/analysis', methods=['POST'])
def process_analysis():
    # Top-level folders
    uploads_dir = 'uploads'
    input_dir = 'input'
    output_dir = 'output'
    images_dir = 'images'

    # Create fresh folders
    for d in [uploads_dir, input_dir, output_dir, images_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    # --- Check for uploaded file ---
    if 'zipfile' not in request.files:
        return {"error": "No zipfile part in the request"}, 400

    file = request.files['zipfile']
    if file.filename == '':
        return {"error": "No file selected"}, 400

    if not file.filename.endswith('.zip'):
        return {"error": "Invalid file type, please upload a .zip file"}, 400

    uploaded_filepath = os.path.join(uploads_dir, file.filename)
    file.save(uploaded_filepath)

    # Extract zip directly into input/
    extract_zip_to_folder(uploaded_filepath, input_dir)

    # --- Get parameters ---
    spacing = int(request.form.get('spacing', 10000))
    reference_year = int(request.form.get('reference_year', 1991))
    side = request.form.get('side', 'both')
    startYear = request.form.get('startYear', None)
    endYear = request.form.get('endYear', None)


    # --- Run model.py in analysis mode ---
    model_script_path = os.path.abspath('model/model.py')
    
    command = [
        'python', '-u', model_script_path,
        '--spacing', str(spacing),
        '--reference_year', str(reference_year),
        '--side', side,
    ]
    if startYear:
        command.extend(['--startYear', str(startYear)])
    if endYear:
        command.extend(['--endYear', str(endYear)])


    result = subprocess.run(
        command,
        cwd=os.path.abspath('.'),
        capture_output=True,
        text=True
    )

    # --- Prepare output zip ---
    output_zip_path = os.path.join(uploads_dir, 'analysis_output.zip')
    with zipfile.ZipFile(output_zip_path, 'w') as zipf:
        # Add output folder
        if os.path.isdir(output_dir):
            zip_directory(output_dir, zipf)
        if os.path.isdir(images_dir):
            zip_directory(images_dir, zipf)
        # Add logs for debugging
        zipf.writestr('stdout.txt', result.stdout)
        zipf.writestr('stderr.txt', result.stderr)
        if result.returncode != 0:
            zipf.writestr('error.txt', f"Model exited with code {result.returncode}")

    # --- Send zip as response ---
    def generate():
        with open(output_zip_path, 'rb') as f:
            yield from f
        # Do not cleanup here, forecast step will need the files

    return Response(generate(), mimetype='application/zip')


@app.route('/api/process/forecast', methods=['POST'])
def process_forecast():
    # Top-level folders
    uploads_dir = 'uploads'
    output_dir = 'output'
    images_dir = 'images'

    # --- Get parameters ---
    forecast_steps = int(request.form.get('forecast_steps', 2))
    n_years_value = int(request.form.get('n_years_value', 10))
    side = request.form.get('side', 'R')
    reference_year = int(request.form.get('reference_year', 1991))
    startYear = request.form.get('startYear', None)
    endYear = request.form.get('endYear', None)

    # --- Run model.py in forecast mode ---
    model_script_path = os.path.abspath('model/model.py')
    
    command = [
        'python', '-u', model_script_path,
        '--forecast_steps', str(forecast_steps),
        '--n_years_value', str(n_years_value),
        '--side', side,
        '--reference_year', str(reference_year),
    ]
    if startYear:
        command.extend(['--startYear', str(startYear)])
    if endYear:
        command.extend(['--endYear', str(endYear)])

    result = subprocess.run(
        command,
        cwd=os.path.abspath('.'),
        capture_output=True,
        text=True
    )

    # --- Prepare output zip ---
    output_zip_path = os.path.join(uploads_dir, 'forecast_output.zip')
    with zipfile.ZipFile(output_zip_path, 'w') as zipf:
        # Add output folder
        if os.path.isdir(output_dir):
            zip_directory(output_dir, zipf)
        if os.path.isdir(images_dir):
            zip_directory(images_dir, zipf)
        # Add logs for debugging
        zipf.writestr('stdout.txt', result.stdout)
        zipf.writestr('stderr.txt', result.stderr)
        if result.returncode != 0:
            zipf.writestr('error.txt', f"Model exited with code {result.returncode}")

    # --- Send zip as response ---
    def generate():
        with open(output_zip_path, 'rb') as f:
            yield from f
        # Clean up all temp files after sending
        cleanup([os.path.join(uploads_dir, 'analysis_output.zip'), os.path.join(uploads_dir, 'forecast_output.zip'), 'input', 'output', 'images'])

    return Response(generate(), mimetype='application/zip')


@app.route('/')
def home():
    return "Backend is working"

if __name__ == '__main__':
    app.run(debug=True, port=5000)
