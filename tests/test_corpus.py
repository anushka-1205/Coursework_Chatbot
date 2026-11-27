import json
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient

from coursework_rag.api import create_app
from coursework_rag.corpus import build, load_evidence, open_tutor
from coursework_rag.schema import AskRequest


def test_caption_sidecar_keeps_source_times_and_original(tmp_path: Path):
    archive = tmp_path / "sources.zip"
    with ZipFile(archive, "w") as file:
        file.writestr("lectures/demo.mp4", b"video source fixture")
    manifest = tmp_path / "course.json"
    manifest.write_text(json.dumps({"sources": [
        {"path": "lectures/demo.mp4", "course_id": "ml", "role": "other", "topic": "Clustering"},
    ]}), encoding="utf-8")
    captions = tmp_path / "captions"
    captions.mkdir()
    (captions / "demo.vtt").write_text("WEBVTT\n\n00:00:18.000 --> 00:00:23.000\nClustering groups similar data points.\n", encoding="utf-8")
    (captions / "manifest.json").write_text(json.dumps({"sources": [
        {"path": "demo.vtt", "course_id": "ml", "role": "transcript", "video_path": "lectures/demo.mp4",
         "origin": "automatic_audio_transcription", "topic": "Clustering"},
    ]}), encoding="utf-8")
    runtime = tmp_path / "runtime"
    report = build([archive], manifest, runtime, media=False, captions=(captions,))
    assert report["diagnostics"][0]["reason"] == "Timestamped captions indexed"
    assert (runtime / report["evidence_file"]).is_file()
    file = load_evidence(runtime)[0]
    assert file.locator["origin"] == "automatic_audio_transcription"
    tutor = open_tutor(runtime, offline=True)
    result = tutor.ask(AskRequest("ml", "Where does the lecture explain clustering groups?", "search"))
    assert result.citations[0]["locator"]["start_seconds"] == 18
    client = TestClient(create_app(runtime, tutor, study_workspace=False))
    response = client.get(f"/api/courses/ml/evidence/{file.id}/original", headers={"Range": "bytes=0-4"})
    assert response.status_code == 206
    assert response.content == b"video"
    assert client.get(f"/api/courses/speech/evidence/{file.id}/original").status_code == 404

    # A portable corpus can link to its caption data without bundling the recording.
    metadata = json.loads((runtime / "index.json").read_text(encoding="utf-8"))
    metadata["inputs"] = ["../captions"]
    (runtime / "index.json").write_text(json.dumps(metadata), encoding="utf-8")
    portable = TestClient(create_app(runtime, tutor, study_workspace=False))
    response = portable.get(f"/api/courses/ml/evidence/{file.id}/original")
    assert response.status_code == 200
    assert response.text.startswith("WEBVTT")
    assert portable.get("/api/study/ml").status_code == 404


def test_supplied_playlist_caption_can_map_source_without_download(tmp_path: Path):
    archive = tmp_path / "sources.zip"
    with ZipFile(archive, "w"):
        pass
    manifest = tmp_path / "sources.json"
    video_id = "F5N-20_rJkX"
    manifest.write_text(json.dumps({"playlists": [{"course_id": "nlp", "videos": [
        {"id": video_id, "title": "Language model lecture", "also_courses": ["conversational-ai"]},
    ]}]}), encoding="utf-8")
    captions = tmp_path / "video-captions"
    captions.mkdir()
    (captions / f"NLP lecture [{video_id}].en.vtt").write_text(
        "WEBVTT\nLanguage: en\n\n00:00:41.000 --> 00:00:49.000\nA language model estimates sequence likelihood.\n", encoding="utf-8")
    (captions / f"{video_id}.hi.vtt").write_text(
        "WEBVTT\nLanguage: hi\n\n00:00:41.000 --> 00:00:49.000\nमॉडल भाषा\n", encoding="utf-8")
    (captions / "transcript.txt").write_text("An untimed duplicate.", encoding="utf-8")
    runtime = tmp_path / "runtime"
    report = build([archive], manifest, runtime, media=False, captions=(captions,))
    assert report["indexed_playlist_video_ids"] == [video_id]
    block, shared = load_evidence(runtime)
    assert (block.course_id, shared.course_id) == ("nlp", "conversational-ai")
    assert block.id != shared.id
    assert block.locator["languages"] == ["en"]
    assert block.locator["video_url"] == f"https://www.youtube.com/watch?v={video_id}"
