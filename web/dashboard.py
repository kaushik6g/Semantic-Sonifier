"""Streamlit companion to the original music workflow."""

import json
import secrets

import requests
import streamlit as st


def show(result):
    for warning in result["warnings"]:
        st.warning(warning)
    st.text(result["caption"])
    st.caption("Input mood scores")
    for mood, value in result["mood_scores"].items():
        st.progress(float(value), text=f"{mood} · {value:.1%}")
    if result.get("rule_prompt") and result["mode"] == "legacy":
        st.caption("Original rule-based prompt")
        st.text(result["rule_prompt"])
    scene = result.get("scene")
    if scene:
        st.text(scene["primary_emotion"])
        st.text(scene["scene_summary"])
        st.text(scene["brief_explanation"])
        st.progress(
            scene["confidence"], text=f"Model confidence · {scene['confidence']:.0%}"
        )
        st.text(
            "Preferences applied · "
            + (", ".join(scene["user_preferences_applied"]) or "None")
        )
        with st.expander("Scene details"):
            st.json(scene)
    m = result["metrics"]
    tokens = sum(m[k] for k in ("input_tokens", "output_tokens") if k in m)
    st.caption(f"Interpretation · {m['total_ms']:.0f} ms · {tokens or '—'} tokens")
    with st.expander("Sources and execution"):
        if not result["sources"]:
            st.caption("No references used")
        for d in result["sources"]:
            st.text(f"{d['source']} · {d['score']:.2f}")
            st.text(d["text"])
        for i, event in enumerate(result["tools"], 1):
            st.text(
                f"{i}. {event['name']} · {event['ms']} ms · "
                + ("OK" if event["success"] else "Failed")
            )
        if result["evaluation"]:
            st.caption("Evaluation and revisions")
            st.json(result["evaluation"])
            st.json(result["refinements"])
        st.json(m)


def dashboard(base):
    state = st.session_state
    if "session_key" not in state:
        state.session_key = secrets.token_hex(32)
    headers = {"X-Session-Key": state.session_key}

    def call(route, method="POST", **kwargs):
        response = requests.request(
            method, base + "/api/v2/" + route, headers=headers, timeout=255, **kwargs
        )
        if not response.ok:
            detail = (
                response.json().get("detail")
                if "application/json" in response.headers.get("content-type", "")
                else None
            )
            raise ValueError(
                detail
                if isinstance(detail, str)
                else "Check the API and analysis settings."
            )
        return response.json()

    st.subheader("Scene director")
    st.caption("Analysis only · no audio generation")
    if st.button("Clear session memory"):
        try:
            call("memory", "DELETE")
            st.success("Memory cleared")
        except (ValueError, requests.RequestException):
            st.warning("Local view cleared. Server memory was disabled or unreachable.")
        state.session_key = secrets.token_hex(32)
        for key in (
            "views",
            "notes",
            "instruction",
            "scene_upload",
            "scene_caption",
            "scene_scores",
        ):
            state.pop(key, None)
    source = st.radio("Scene source", ["Image", "Caption and scores"], horizontal=True)
    upload = None
    if source == "Image":
        upload = st.file_uploader(
            "Scene image · JPEG or PNG, up to 8 MiB",
            type=["jpg", "jpeg", "png"],
            key="scene_upload",
        )
        if upload:
            st.image(upload, width=300)
        else:
            st.info("Choose an image to explore its mood and visual details.")
        ready = bool(upload)
    else:
        st.caption(
            "Use existing evidence without running image models. Enter scores between 0 and 1."
        )
        caption = st.text_input("Scene caption", key="scene_caption", max_chars=500)
        scores = st.text_input(
            "Mood scores as JSON",
            key="scene_scores",
            placeholder='{"calm": 0.6, "dark": 0.3}',
            max_chars=1600,
        )
        ready = bool(caption.strip() and scores.strip())
    provider = st.selectbox("Provider", ["ollama", "gemini"])
    if provider == "gemini":
        st.warning(
            "Gemini receives caption, moods, preferences and enabled context. Avoid sensitive information. Images stay on the API server."
        )
    notes = st.text_input(
        "Preferences · atmosphere, genres, instruments or setting",
        max_chars=500,
        key="notes",
    )
    request = st.text_input(
        "Follow-up · e.g. reduce the emotional intensity",
        key="instruction",
        max_chars=500,
    )
    compare = st.checkbox(
        "Compare legacy, intelligent and retrieval analysis (two model runs)"
    )
    rag = st.checkbox("Include local knowledge", disabled=compare)
    prefs = {"description": notes} if notes.strip() else {}
    options = {
        "mode": "intelligent",
        "provider": provider,
        "preferences": prefs,
        "instruction": request or None,
        "rag": rag and not compare,
    }
    try:
        if st.button("Analyze scene", type="primary", disabled=not ready):
            state.views = {}
            with st.spinner("Interpreting the scene…"):
                if upload:
                    r = call(
                        "analyze",
                        files={"image": ("scene", upload.getvalue(), upload.type)},
                        data={"options": json.dumps(options)},
                    )
                else:
                    try:
                        parsed = json.loads(scores)
                        if (
                            not isinstance(parsed, dict)
                            or not parsed
                            or not all(
                                type(x) in (int, float) and 0 <= x <= 1
                                for x in parsed.values()
                            )
                        ):
                            raise ValueError
                    except ValueError:
                        st.error(
                            "Use a JSON object with numeric scores between 0 and 1."
                        )
                        return
                    r = call(
                        "interpret",
                        json={**options, "caption": caption, "mood_scores": parsed},
                    )
                facts = {"caption": r["caption"], "mood_scores": r["mood_scores"]}
                if compare:
                    state.views["Legacy"] = dict(
                        call("interpret", json=facts), rule_prompt=r.get("rule_prompt")
                    )
                state.views["Intelligent" if not options["rag"] else "Retrieval"] = r
                if compare:
                    other = call("interpret", json={**facts, **options, "rag": True})
                    state.views["Retrieval"] = other
        if state.get("views"):
            views = state.views
            last = list(views.values())[-1]
            if last["scene"] and st.button(
                "Apply follow-up", disabled=not request.strip()
            ):
                with st.spinner("Revising interpretation…"):
                    state.views["Revision"] = call(
                        "refine",
                        json=dict(
                            **options,
                            previous=last["scene"],
                            caption=last["caption"],
                            mood_scores=last["mood_scores"],
                        ),
                    )
            for tab, r in zip(st.tabs(list(views)), views.values()):
                with tab:
                    show(r)
    except requests.RequestException:
        st.error(
            "Could not complete analysis. Check that the API is running and retry."
        )
    except ValueError as e:
        st.error(str(e))
