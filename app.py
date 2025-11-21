from flask import Flask, render_template, request, jsonify
import whisper
import os
import tempfile
import time

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

print("Загрузка модели Whisper...")
model = whisper.load_model("base")
print("Модель загружена успешно!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400

        audio_file = request.files['audio']
        language = request.form.get('language', 'auto')

        if audio_file.filename == '':
            return jsonify({'error': 'Empty filename'}), 400

        with tempfile.NamedTemporaryFile(delete=False, suffix='.webm') as temp_audio:
            audio_file.save(temp_audio.name)
            temp_path = temp_audio.name

        try:
            transcribe_options = {
                'fp16': False,
                'language': None if language == 'auto' else language
            }

            print(f"Начинаем транскрипцию файла: {temp_path}")
            start_time = time.time()

            result = model.transcribe(temp_path, **transcribe_options)

            elapsed_time = time.time() - start_time
            print(f"Транскрипция завершена за {elapsed_time:.2f} секунд")

            text = result['text'].strip()
            detected_language = result.get('language', 'unknown')

            return jsonify({
                'success': True,
                'text': text,
                'language': detected_language,
                'processing_time': round(elapsed_time, 2)
            })

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    except Exception as e:
        import traceback
        print(f"Ошибка при транскрипции: {str(e)}")
        print(f"Полный traceback:")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    import sys
    import io

    # Устанавливаем UTF-8 для вывода в консоль Windows
    if sys.platform == 'win32':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    print("\n" + "="*50)
    print("🎤 Speech-to-Text приложение запущено!")
    print("="*50)
    print("\nОткройте в браузере: http://localhost:5000")
    print("\nДля остановки нажмите Ctrl+C")
    print("="*50 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
