"""Interface Streamlit pour une ou plusieurs fenêtres UCI HAR."""

import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from smartmove.data import ARTIFACTS, LABELS, read_input_csv

st.set_page_config(page_title="SmartMove", page_icon="📱", layout="wide")

DISPLAY_FEATURES = {
    "tBodyAccMag-mean()": "Accéléromètre · amplitude moyenne",
    "tBodyAccMag-std()": "Accéléromètre · écart-type",
    "tBodyGyroMag-mean()": "Gyroscope · amplitude moyenne",
    "tBodyGyroMag-std()": "Gyroscope · écart-type",
    "angle(X,gravityMean)": "Angle entre X et la gravité",
    "angle(Y,gravityMean)": "Angle entre Y et la gravité",
    "angle(Z,gravityMean)": "Angle entre Z et la gravité",
}


@st.cache_resource
def load_artifacts():
    schema = json.loads((ARTIFACTS / "schema.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(ARTIFACTS / "pipeline.joblib")
    first_estimator = next(estimator for _, estimator in pipeline.steps if estimator != "passthrough")
    if schema["features"] != first_estimator.feature_names_in_.tolist():
        raise ValueError("Le schéma fourni ne correspond pas au pipeline entraîné.")
    content = (ARTIFACTS / "exemples.csv").read_bytes()
    demo = read_input_csv(content, schema["features"])
    metadata = json.loads((ARTIFACTS / "exemples.json").read_text(encoding="utf-8"))
    return schema, pipeline, demo, metadata, content


def feature_chart(row):
    values = pd.DataFrame(
        [(label, float(value)) for column, value in row.items()
         if (label := DISPLAY_FEATURES.get(column.split("__", 1)[1]))],
        columns=["Variable", "Valeur"],
    )
    return (
        alt.Chart(values).mark_bar(cornerRadiusEnd=3, size=16)
        .encode(
            x=alt.X("Valeur:Q", title="Valeur normalisée UCI HAR",
                    scale=alt.Scale(domain=[min(-1, values.Valeur.min()), max(1, values.Valeur.max())])),
            y=alt.Y("Variable:N", title=None, sort=values["Variable"].tolist(),
                    axis=alt.Axis(labelLimit=250)),
            color=alt.condition(alt.datum.Valeur > 0, alt.value("#0b766d"), alt.value("#4073a1")),
            tooltip=["Variable:N", alt.Tooltip("Valeur:Q", format=".4f")],
        ).properties(height=240)
    )


def main():
    st.title("SmartMove")
    st.write("Reconnaître six activités humaines à partir des mesures d’un smartphone.")
    try:
        schema, pipeline, demo, metadata, example_bytes = load_artifacts()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Impossible de charger les fichiers du modèle. {exc}")
        st.stop()
    st.caption(f"{schema['model']} · 561 caractéristiques UCI HAR · fenêtres de 2,56 s")
    mode = st.radio("Source des observations", ["Exemples UCI HAR", "Importer un CSV"], horizontal=True)

    if mode == "Exemples UCI HAR":
        i = st.selectbox("Fenêtre de démonstration", range(len(metadata)),
                         format_func=lambda n: f"{LABELS[metadata[n]['label']]} · sujet {metadata[n]['subject']}")
        X = demo.iloc[[i]]
        record = metadata[i]
        st.caption(f"Test officiel · sujet {record['subject']} · ligne {record['row']} · "
                   f"activité annotée : {LABELS[record['label']]}")
    else:
        st.download_button("Télécharger un CSV d’exemple", example_bytes, "exemples_smartmove.csv", "text/csv")
        upload = st.file_uploader(
            "Fichier de caractéristiques", type="csv",
            help="CSV UTF-8 séparé par des virgules. Garder les 561 noms dans l’ordre du fichier d’exemple.",
        )
        if upload is None:
            st.info("Ajoutez un CSV au format d’exemple pour obtenir les prédictions.")
            return
        try:
            X = read_input_csv(upload.getvalue(), schema["features"])
        except ValueError as exc:
            st.error(f"Fichier incompatible. {exc}")
            return
        st.caption(f"{len(X)} observation(s) importée(s).")

    predictions = [LABELS[int(label)] for label in pipeline.predict(X)]
    if len(predictions) > 1:
        table = pd.DataFrame({"Observation": range(1, len(X) + 1), "Activité prédite": predictions})
        st.dataframe(table, hide_index=True, width="stretch")
        i = st.selectbox("Observation à visualiser", range(len(X)), format_func=lambda n: f"Observation {n + 1}")
    else:
        i = 0

    st.metric("Activité prédite", predictions[i])
    st.subheader("Profil de l’observation")
    st.altair_chart(feature_chart(X.iloc[i]), width="stretch")
    with st.expander("Voir les 561 caractéristiques"):
        st.dataframe(X.iloc[i].rename("Valeur").rename_axis("Variable").reset_index(),
                     hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
