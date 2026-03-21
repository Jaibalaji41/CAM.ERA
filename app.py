from flask import Flask, render_template, request, redirect, url_for, Response, session
import cv2
import numpy as np
import time
from database import init_db, log_event, get_user_events, register_user, verify_user, clear_user_data, get_filtered_dashboard_events
from prediction import generate_analytics, predict_crowd
import os
import glob
from datetime import datetime
from flask import jsonify

try:
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
except ImportError:
    model = None
    print("WARNING: ultralytics (YOLO) not found. Object detection won't work.")

app = Flask(__name__)
app.secret_key = 'smart_crowd_secret_key'
LOG_DELAY = 10  # Seconds

camera = None
camera_source = None

current_people_count = 0
current_crowd_level = "Safe"
is_camera_active = False

video_writer = None
record_start_time = 0

def manage_video_storage():
    try:
        if not os.path.exists('static/videos'):
            os.makedirs('static/videos')
        videos = glob.glob('static/videos/alert_*.mp4')
        if len(videos) > 4:
            videos.sort(key=os.path.getctime)
            vids_to_delete = videos[:-4]
            for v in vids_to_delete:
                try:
                    os.remove(v)
                except:
                    pass
    except Exception as e:
        print("Video storage error:", e)

def get_camera():
    global camera, camera_source
    if camera_source is None:
        return None
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(camera_source)
    return camera

@app.route('/set_camera', methods=['POST'])
def set_camera():
    global camera_source, camera
    
    cam_type = request.form.get('camera_type')
    
    if cam_type == "webcam":
        camera_source = 0
        if camera is not None:
            camera.release()
        camera = cv2.VideoCapture(camera_source)
        return render_template("camera.html", success="Webcam connected successfully")
        
    elif cam_type == "cctv":
        stream_url = request.form.get('stream_url')
        if not stream_url or not stream_url.startswith("rtsp://"):
            return render_template("camera.html", error="Invalid Stream URL")
            
        test_cam = cv2.VideoCapture(stream_url)
        if not test_cam.isOpened():
            return render_template("camera.html", error="Unable to connect to camera")
        test_cam.release()
        
        camera_source = stream_url
        if camera is not None:
            camera.release()
        camera = cv2.VideoCapture(camera_source)
        return render_template("camera.html", success="Camera Connected Successfully ✅")
        
    return redirect('/camera')

@app.route("/")
def index():
    return render_template("home.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        email = request.form.get("email")
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")
        
        if password != confirm_password:
            return render_template("register.html", error="Passwords do not match")
            
        if register_user(username, email, password):
            return redirect(url_for("login"))
        else:
            return render_template("register.html", error="Username already exists")
            
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        user_id = verify_user(username, password)
        if user_id:
            session['username'] = username
            session['user_id'] = user_id
            
            portal = session.get('portal', 'camera')
            if portal == 'analytics':
                return redirect(url_for("dashboard"))
            else:
                return redirect(url_for("camera_page"))
        else:
            return render_template("login.html", error="Invalid username or password")
            
    portal = request.args.get("portal")
    if portal:
        session['portal'] = portal
        
    return render_template("login.html")

@app.route("/logout")
def logout():
    global camera
    if camera is not None:
        camera.release()
        camera = None
        
    session.pop('username', None)
    session.pop('user_id', None)
    session.pop('portal', None)
    return redirect(url_for("index"))

def generate_frames(user_id):
    global camera, current_people_count, current_crowd_level, is_camera_active
    global video_writer, record_start_time, camera_source
    
    if camera_source is not None and (camera is None or not camera.isOpened()):
        camera = cv2.VideoCapture(camera_source)
        time.sleep(1) # Wait for camera to initialize
        
    last_log_time = 0
    LOG_DELAY = 10
    THRESHOLD = 1
    
    frame_count = 0
    cached_boxes = []
    people_count = 0
    
    try:
        while True:
            if camera_source is None:
                is_camera_active = False
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "No Camera Selected", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
                _, buffer = cv2.imencode('.jpg', blank)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                time.sleep(0.5)
                continue

            is_camera_active = True
            
            if camera is None or not camera.isOpened():
                camera = cv2.VideoCapture(camera_source)
                time.sleep(1)
                continue
                
            success = False
            try:
                success, frame = camera.read()
            except:
                pass
                
            if not success:
                if camera:
                    camera.release()
                camera = None
                is_camera_active = False
                time.sleep(1) # Prevent rapid loop crashing on camera disconnect
                continue
                
            frame_count += 1
            frame = cv2.resize(frame, (416, 320))
            
            if frame_count % 3 == 0:
                people_count = 0
                cached_boxes = []
                
                if model:
                    results = model(frame, classes=[0], max_det=10, verbose=False) # 0 is person
                    for r in results:
                        boxes = r.boxes
                        for box in boxes:
                            people_count += 1
                            x1, y1, x2, y2 = box.xyxy[0]
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                            cached_boxes.append((x1, y1, x2, y2))
                            
            # --- Heatmap Generation ---
            heatmap = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
            for (x1, y1, x2, y2) in cached_boxes:
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                if 0 <= center_y < heatmap.shape[0] and 0 <= center_x < heatmap.shape[1]:
                    heatmap[center_y, center_x] += 1.0

            heatmap = cv2.GaussianBlur(heatmap, (51, 51), 0)

            if np.max(heatmap) > 0:
                heatmap = heatmap / np.max(heatmap)

            heatmap_uint8 = np.uint8(255 * heatmap)
            colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

            frame = cv2.addWeighted(frame, 0.7, colored_heatmap, 0.3, 0)
            # --------------------------

            # Draw persistent boxes
            for (x1, y1, x2, y2) in cached_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
            # Overlay
            cv2.putText(frame, f"People Count: {people_count}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            current_time = time.time()
            current_people_count = people_count
            
            if people_count >= 7:
                current_crowd_level = "High"
                cv2.putText(frame, "WARNING: HIGH CROWD DETECTED", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            elif people_count >= 4:
                current_crowd_level = "Moderate"
            else:
                current_crowd_level = "Safe"
                
            # Start recording condition
            if current_crowd_level == "High":
                if video_writer is None:
                    manage_video_storage()
                    timestamp_str = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
                    mp4_filename = f"static/videos/alert_{timestamp_str}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    width = frame.shape[1]
                    height = frame.shape[0]
                    video_writer = cv2.VideoWriter(mp4_filename, fourcc, 10.0, (width, height))
                    record_start_time = time.time()
                    
            if video_writer is not None:
                video_writer.write(frame)
                if time.time() - record_start_time >= 10:
                    video_writer.release()
                    video_writer = None
                    manage_video_storage()
            
            # Checking condition for event
            if people_count > THRESHOLD and (current_time - last_log_time) > LOG_DELAY:
                log_event(user_id, people_count)
                last_log_time = current_time
            
            time.sleep(0.05)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    finally:
        if camera:
            camera.release()
        camera = None
        is_camera_active = False

@app.route("/video_feed")
def video_feed():
    if 'user_id' not in session:
        return "Unauthorized", 401
    return Response(generate_frames(session['user_id']), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/camera")
def camera_page():
    if 'username' not in session:
        return redirect(url_for("login"))
    return render_template("camera.html")

@app.route("/dashboard")
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for("login"))
        
    start_time = request.args.get('start_time')
    end_time = request.args.get('end_time')
    min_count = request.args.get('min_count')
    max_count = request.args.get('max_count')
    
    if start_time or end_time or min_count or max_count:
        events = get_filtered_dashboard_events(session['user_id'], start_time, end_time, min_count, max_count)
    else:
        events = get_user_events(session['user_id'])
        
    return render_template("dashboard.html", events=events)

@app.route("/api/status")
def api_status():
    if 'user_id' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify({
        "camera_active": is_camera_active,
        "people_count": current_people_count,
        "crowd_level": current_crowd_level
    })

@app.route("/analytics")
def analytics():
    if 'user_id' not in session:
        return redirect(url_for("login"))
        
    user_id = session['user_id']
    time_filter = request.args.get('filter', 'all')
    
    events = get_user_events(user_id, time_filter)
    
    total_events = len(events)
    counts = [e[2] for e in events]
    avg_crowd = int(sum(counts)/total_events) if total_events > 0 else 0
    max_crowd = max(counts) if total_events > 0 else 0
    alerts_triggered = len([e for e in events if e[3] == 'High'])
    
    recent_alerts = [e for e in events if e[3] == 'High'][:5]
    
    trend = "Stable"
    if len(counts) >= 2:
        if counts[0] > counts[1]:
            trend = "Increasing"
        elif counts[0] < counts[1]:
            trend = "Decreasing"
            
    img_names = generate_analytics(user_id, time_filter)
    line_img = img_names.get('line', '')
    pie_img = img_names.get('pie', '')
    bar_img = img_names.get('bar', '')
    alert_img = img_names.get('alert', '')
    
    return render_template("analytics.html", 
        img_names=img_names,
        line_img=line_img,
        pie_img=pie_img,
        bar_img=bar_img,
        alert_img=alert_img,
        events=events,
        total_events=total_events,
        avg_crowd=avg_crowd,
        max_crowd=max_crowd,
        alerts_triggered=alerts_triggered,
        recent_alerts=recent_alerts,
        trend=trend,
        current_filter=time_filter
    )

@app.route("/clear_data", methods=["POST"])
def clear_data():
    if 'user_id' not in session:
        return redirect(url_for("login"))
    clear_user_data(session['user_id'])
    return redirect(url_for("analytics"))

@app.route("/clear_dashboard_data", methods=["POST"])
def clear_dashboard_data_route():
    if 'user_id' not in session:
        return redirect(url_for("login"))
    clear_user_data(session['user_id'])
    return redirect(url_for("dashboard"))

@app.route("/download_csv")
def download_csv():
    if 'user_id' not in session:
        return redirect(url_for("login"))
        
    import csv
    from io import StringIO
    
    events = get_user_events(session['user_id'])
    si = StringIO()
    cw = csv.writer(si)
    cw.writerow(['Event ID', 'Time', 'People Count', 'Crowd Level'])
    for e in events:
        cw.writerow(e)
        
    output = si.getvalue()
    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=crowd_analytics_export.csv"}
    )

@app.route("/prediction")
def prediction_page():
    if 'user_id' not in session:
        return redirect(url_for("login"))
    result = predict_crowd(session['user_id'])
    return render_template("prediction.html", result=result)

@app.route("/videos")
def videos_page():
    if 'user_id' not in session:
        return redirect(url_for("login"))
        
    import os
    video_folder = os.path.join('static', 'videos')

    if not os.path.exists(video_folder):
        os.makedirs(video_folder)

    video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
    video_files = sorted(video_files, reverse=True)

    return render_template('videos.html', videos=video_files)

@app.route("/delete_video/<filename>", methods=["POST"])
def delete_video(filename):
    if 'user_id' not in session:
        return redirect(url_for("login"))
    try:
        vid_path = os.path.join('static', 'videos', filename)
        if os.path.exists(vid_path):
            os.remove(vid_path)
    except:
        pass
    return redirect(url_for("videos_page"))

@app.route("/clear_videos", methods=["POST"])
def clear_videos():
    if 'user_id' not in session:
        return redirect(url_for("login"))
    try:
        import glob
        video_paths = glob.glob('static/videos/alert_*.mp4')
        for vp in video_paths:
            os.remove(vp)
    except:
        pass
    return redirect(url_for("videos_page"))

if __name__ == "__main__":
    init_db()
    
    # Try creating static/videos if not exists
    if not os.path.exists('static/videos'):
        try:
            os.makedirs('static/videos')
        except:
            pass

    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
