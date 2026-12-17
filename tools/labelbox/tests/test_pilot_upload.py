import copy
import csv
import importlib.util
import io
import json
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools.labelbox import view_review
from tools.labelbox.column_review import build_candidate, build_form, load_spec, prelabels
from tools.labelbox.create_pilot_project import DATASET_DESCRIPTION, PROJECT_DESCRIPTION
from tools.labelbox.pilot_upload import (
    BATCH_DELETE_WAITS,
    BATCH_FILE,
    BATCH_PREFIX,
    CLIPS,
    COLUMN_REVIEW,
    ITEMS,
    LOOKUP_CHUNK,
    LOOKUP_WAITS,
    NOTICE,
    PILOT,
    PILOT_KEY_PREFIX,
    PILOT_STUDY_KEY_PREFIX,
    PREDICTIONS_NAME,
    PREVIEW,
    STUDY_KEY_PREFIX,
    TEST_KEY_PREFIX,
    UPLOAD_CHUNK,
    VIEW_KEY_PREFIX,
    VIEW_RELABEL,
    VIEW_REVIEW,
    VIEW_STUDY_KEY_PREFIX,
    VIEW_TYPE_REVIEW,
    WORKFLOW_TEST,
    WORKSPACES,
    LabelboxUploadApi,
    StepFailed,
    UploadError,
    Workspace,
    _answers_from_label,
    ensure_upload,
    export_summary,
    flagged_reviews,
    main,
    preview,
    read_plan,
    sha256,
    summarize_export,
)

REPORT = {
    "Left ventricule findings": "Dysfonction légère du ventricule gauche. // Ventricule gauche non-dilaté",
    "Mitral valve findings": "Insuffisance mitrale légère",
    "Visually Estimated EF": 48,
}
A4C = TEST_KEY_PREFIX + "a" * 24
COLOR = TEST_KEY_PREFIX + "b" * 24
OTHER = TEST_KEY_PREFIX + "c" * 24
STUDY = STUDY_KEY_PREFIX + "d" * 24
# The same clips in a pilot folder (`pilot_prepare`).
PILOT_KEYS = tuple(PILOT_KEY_PREFIX + char * 24 for char in "abc")
PILOT_STUDY = PILOT_STUDY_KEY_PREFIX + "d" * 24
TARGETS = WORKSPACES["pilot"]  # the workspace the SDK adapter tests use; main defaults to the test workspace.


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_folder(root: Path, *, candidates=None, listed=None, other=None, keys=(A4C, COLOR, OTHER),
                study=STUDY) -> Path:
    (root / CLIPS).mkdir()
    (root / ITEMS).mkdir()
    a4c, color, view_type = keys
    forms = {a4c: COLUMN_REVIEW, color: COLUMN_REVIEW, view_type: VIEW_TYPE_REVIEW}
    rows = []
    for key, form in forms.items():
        path = root / CLIPS / f"{key}.mp4"
        path.write_bytes(f"video {key}".encode())
        rows.append({"global_key": key, "form": form, "study_key": study, "copy_sha256": sha256(path)})
    if candidates is None:
        candidates = [build_candidate(REPORT, "A4C", "bmode", global_key=a4c, input_kind="video"),
                      build_candidate(REPORT, "A4C", "color_flow", global_key=color, input_kind="video")]
    (root / ITEMS / "candidates.json").write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    write_csv(root / ITEMS / "view_type_items.csv", [{"global_key": key} for key in (other or [view_type])],
              ["global_key"])
    write_csv(root / ITEMS / "global_keys.csv", listed or rows, ["global_key", "form", "study_key", "copy_sha256"])
    return root


# Exported answers as Labelbox writes them: each question and answer carries its display text as `name` and its id
# as `value` (seen in a real export of both forms, 2026-10-20).
def answer(value, children=()):
    return {"feature_id": "f", "feature_schema_id": "s", "name": f"Label of {value}", "value": value,
            "classifications": list(children)}


def radio(question, value, children=()):
    return {"feature_id": "f", "feature_schema_id": "s", "name": f"Text of {question}?", "value": question,
            "radio_answer": answer(value, children)}


def checklist(question, answers):
    return {"feature_id": "f", "feature_schema_id": "s", "name": f"Text of {question}?", "value": question,
            "checklist_answers": list(answers)}


def column_review_label(candidate):
    columns = [answer(c["concept"], [radio(c["concept"] + "__value", c["value"]),
                                     radio(c["concept"] + "__status", "yes")]) for c in candidate["columns"]]
    return [radio("uninterpretable", "no", [
        radio("view", candidate["view"]), radio("modality", candidate["modality"]),
        radio("subcostal_level", candidate["level"]),
        checklist("visible_targets", [answer(t) for t in candidate["suggested_targets"]]),
        checklist("review_columns", columns),
        radio("missing_information", "no"), radio("unsupported_information", "no"),
        ]), radio("review_completed", "yes"),
    ]


def label_with_a_structure_unticked(candidate):
    """A column review that leaves its first finding supported on a structure the reviewer unticked."""
    target = load_spec()["fields"][candidate["columns"][0]["concept"]]["target"]
    shown = checklist("visible_targets", [answer(t) for t in candidate["suggested_targets"] if t != target])
    records = column_review_label(candidate)
    children = records[0]["radio_answer"]["classifications"]
    records[0]["radio_answer"]["classifications"] = [shown if item["value"] == "visible_targets" else item for item in children]
    return records


def server_form():
    """The column review form as Labelbox stores it, with a schema id on every question and answer."""
    form = copy.deepcopy(build_form())

    def add_ids(questions, path="root"):
        for question_index, question in enumerate(questions):
            question["featureSchemaId"] = f"{path}.q{question_index}"
            for option_index, option in enumerate(question.get("options", [])):
                option["featureSchemaId"] = f"{path}.q{question_index}.o{option_index}"
                add_ids(option.get("options", []), option["featureSchemaId"])

    add_ids(form["classifications"])
    return form


def exported(key, classifications=None):
    row = {"data_row": {"global_key": key}, "projects": {}}
    if classifications is not None:
        row["projects"]["project"] = {"labels": [{"label_details": {"created_at": "2026-10-20T00:00:00Z"},
                                                  "annotations": {"classifications": classifications}}]}
    return row


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def tearDown(self):
        import shutil

        shutil.rmtree(self.folder)

    def test_reads_rows_and_attaches_only_the_notice_and_the_context(self):
        plan = read_plan(make_folder(self.folder))

        self.assertEqual([row.global_key for row in plan.rows_of(COLUMN_REVIEW)], [A4C, COLOR])
        self.assertEqual([row.global_key for row in plan.rows_of(VIEW_TYPE_REVIEW)], [OTHER])
        other = plan.rows_of(VIEW_TYPE_REVIEW)[0]
        self.assertEqual(other.attachments, (NOTICE,))
        a4c = plan.rows_of(COLUMN_REVIEW)[0]
        self.assertEqual([attachment["name"] for attachment in a4c.attachments],
                         ["Workflow test", "DeepECHO review v5 - original proposals"])

    def test_preview_holds_no_report_text_or_local_path(self):
        plan = read_plan(make_folder(self.folder))
        sent = json.dumps(preview(plan, TARGETS), ensure_ascii=False)

        self.assertGreater(len(plan.candidates[A4C]["columns"]), 0)
        self.assertNotIn("Dysfonction", sent)
        self.assertNotIn("Insuffisance", sent)
        self.assertNotIn("source_text", sent)
        self.assertNotIn("report_context", sent)
        self.assertNotIn(str(self.folder), sent)
        rows = preview(plan, TARGETS)["rows"]
        self.assertEqual(rows[0]["file"], f"{A4C}.mp4")
        self.assertEqual(rows[0]["prelabel_records"], len(prelabels(plan.candidates[A4C])))
        self.assertEqual(rows[2]["prelabel_records"], 0)
        self.assertTrue(all(row["batch"].startswith(BATCH_PREFIX) for row in rows))
        self.assertNotIn(STUDY, sent)

    def test_one_batch_per_study_in_each_project(self):
        plan = read_plan(make_folder(self.folder))

        self.assertEqual(list(plan.batches(COLUMN_REVIEW).values()), [[A4C, COLOR]])
        self.assertEqual(list(plan.batches(VIEW_TYPE_REVIEW).values()), [[OTHER]])

    def test_refuses_a_changed_or_missing_copy(self):
        folder = make_folder(self.folder)
        (folder / CLIPS / f"{A4C}.mp4").write_bytes(b"another video")
        with self.assertRaisesRegex(UploadError, "missing or differs"):
            read_plan(folder)
        (folder / CLIPS / f"{A4C}.mp4").unlink()
        with self.assertRaisesRegex(UploadError, "missing or differs"):
            read_plan(folder)

    def test_refuses_keys_of_neither_kind_or_of_both(self):
        for keys in (["radar-other-" + "a" * 24], [A4C, PILOT_KEYS[1]]):
            rows = [{"global_key": key, "form": COLUMN_REVIEW, "study_key": STUDY, "copy_sha256": "0" * 64}
                    for key in keys]
            with tempfile.TemporaryDirectory() as folder:
                with self.assertRaisesRegex(UploadError, "all of one kind of folder"):
                    read_plan(make_folder(Path(folder), listed=rows))

    def test_a_pilot_folder_is_read_as_the_pilots(self):
        plan = read_plan(make_folder(self.folder, keys=PILOT_KEYS, study=PILOT_STUDY))

        self.assertIs(plan.kind, PILOT)
        self.assertEqual(plan.rows_of(VIEW_TYPE_REVIEW)[0].attachments, (PILOT.notice,))
        self.assertEqual(plan.rows_of(COLUMN_REVIEW)[0].attachments[0]["name"], "RADAR caption pilot")
        self.assertTrue(all(name.startswith("RADAR pilot study ") for name in plan.batches(COLUMN_REVIEW)))
        self.assertIs(plan.only(COLUMN_REVIEW).kind, PILOT)
        self.assertNotEqual(PILOT.predictions_name, WORKFLOW_TEST.predictions_name)
        with tempfile.TemporaryDirectory() as folder:
            self.assertIs(read_plan(make_folder(Path(folder))).kind, WORKFLOW_TEST)

    def test_refuses_a_study_key_of_the_other_kind(self):
        with self.assertRaisesRegex(UploadError, "opaque pilot study key"):
            read_plan(make_folder(self.folder, keys=PILOT_KEYS, study=STUDY))

    def test_refuses_candidates_of_another_form_version(self):
        old = build_candidate(REPORT, "A4C", "bmode", global_key=A4C, input_kind="video")
        old["version"] = 2
        color = build_candidate(REPORT, "A4C", "color_flow", global_key=COLOR, input_kind="video")
        with self.assertRaisesRegex(UploadError, "built for column review v2, not the committed v5"):
            read_plan(make_folder(self.folder, candidates=[old, color]))

    def test_refuses_a_plain_study_id(self):
        rows = [{"global_key": A4C, "form": COLUMN_REVIEW, "study_key": "1.2.840.113619.2.1", "copy_sha256": "0" * 64}]
        folder = make_folder(self.folder, listed=rows)
        with self.assertRaisesRegex(UploadError, "opaque workflow test study key"):
            read_plan(folder)

    def test_refuses_items_that_do_not_match_the_listed_forms(self):
        folder = make_folder(self.folder, candidates=[
            build_candidate(REPORT, "A4C", "bmode", global_key=A4C, input_kind="video")])
        with self.assertRaisesRegex(UploadError, "column_review items"):
            read_plan(folder)

    def test_refuses_a_folder_without_items(self):
        with self.assertRaisesRegex(UploadError, "no review items"):
            read_plan(self.folder)

    def test_one_form_alone(self):
        plan = read_plan(make_folder(self.folder)).only(VIEW_TYPE_REVIEW)

        self.assertEqual([row.global_key for row in plan.rows], [OTHER])
        self.assertEqual(plan.candidates, {})
        self.assertEqual(plan.forms(), [VIEW_TYPE_REVIEW])


class FakeApi:
    def __init__(self, existing=(), unprocessed=()):
        self.existing = set(existing)
        self.unprocessed = set(unprocessed)
        self.calls = []
        self.uploaded = []
        self.batches = {}
        self.prelabeled = None
        self.import_names = []  # the names of the prelabel imports the project holds.

    def ensure_workspace(self, forms, *, create, replace_form=False):
        self.calls.append(("workspace", tuple(forms), create))
        self.replace_form = replace_form
        return Workspace(datasets={form: f"dataset-{form}" for form in forms},
                         projects={form: f"project-{form}" for form in forms},
                         ontologies={form: f"ontology-{form}" for form in forms})

    def existing_global_keys(self, workspace, rows):
        return self.existing & {row.global_key for row in rows}

    def remove_unprocessed(self, keys):
        removed = self.unprocessed & set(keys)
        self.calls.append(("remove unprocessed", tuple(sorted(removed))))
        self.existing -= removed
        self.unprocessed -= removed
        return removed

    def upload_rows(self, workspace, rows):
        self.calls.append("upload")
        self.uploaded.extend(row.global_key for row in rows)
        self.existing.update(row.global_key for row in rows)

    def ensure_batches(self, project, plan):
        self.calls.append(("batches", project))
        known = self.batches.setdefault(project, {})
        new = {name: keys for name, keys in plan.items() if name not in known}
        known.update(new)
        return len(new)

    def prelabel_imports(self, workspace, form, name):
        self.calls.append(("imports", form, name))
        return self.import_names.count(name)

    def ensure_prelabels(self, workspace, candidates, *, name, refresh=False, form=COLUMN_REVIEW):
        self.calls.append(("prelabels", refresh))
        self.prelabel_name = name
        if self.prelabeled is not None and not refresh:
            return False
        self.prelabeled = [candidate["global_key"] for candidate in candidates]
        return True


class OrchestrationTests(unittest.TestCase):
    def test_uploads_missing_rows_then_batches_then_prelabels(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        api = FakeApi(existing={COLOR})

        result = ensure_upload(api, plan)

        self.assertEqual(api.uploaded, [A4C, OTHER])
        self.assertEqual(result.uploaded, 2)
        self.assertEqual(api.calls, [("workspace", (COLUMN_REVIEW, VIEW_TYPE_REVIEW), True),
                                     ("remove unprocessed", ()), "upload",
                                     ("batches", f"project-{COLUMN_REVIEW}"),
                                     ("batches", f"project-{VIEW_TYPE_REVIEW}"), ("prelabels", True)])
        self.assertEqual(api.prelabeled, [A4C, COLOR])
        self.assertTrue(result.prelabels_imported)

    def test_uploads_again_the_rows_labelbox_never_processed(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        api = FakeApi(existing={A4C, COLOR}, unprocessed={COLOR})

        result = ensure_upload(api, plan)

        self.assertEqual(api.uploaded, [COLOR, OTHER])
        self.assertEqual((result.uploaded, result.replaced), (2, 1))
        self.assertEqual(api.calls[1:3], [("remove unprocessed", (COLOR,)), "upload"])

    def test_each_kind_imports_its_prelabels_under_its_own_name(self):
        for folder_keys, study, kind in (((A4C, COLOR, OTHER), STUDY, WORKFLOW_TEST),
                                         (PILOT_KEYS, PILOT_STUDY, PILOT)):
            with tempfile.TemporaryDirectory() as folder:
                plan = read_plan(make_folder(Path(folder), keys=folder_keys, study=study))
            api = FakeApi()
            ensure_upload(api, plan)
            self.assertEqual(api.prelabel_name, kind.predictions_name)

    def test_second_run_changes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        api = FakeApi()
        ensure_upload(api, plan)

        result = ensure_upload(api, plan)

        self.assertEqual(result.uploaded, 0)
        self.assertEqual(result.created_batches, {COLUMN_REVIEW: 0, VIEW_TYPE_REVIEW: 0})
        self.assertFalse(result.prelabels_imported)
        self.assertEqual(api.calls[-1], ("prelabels", False))

    def test_the_view_and_type_form_alone_needs_no_prelabels(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder))).only(VIEW_TYPE_REVIEW)
        api = FakeApi()

        result = ensure_upload(api, plan)

        self.assertEqual(api.uploaded, [OTHER])
        self.assertFalse(result.prelabels_imported)
        self.assertNotIn(("prelabels", True), api.calls)


class FakeProject:
    def __init__(self, name, description=PROJECT_DESCRIPTION, media_type="video", ontology=None, labels=0):
        self.name, self.description, self.media_type = name, description, media_type
        self.uid = f"project-{name}"
        self._ontology = ontology
        self.labels = labels
        self.batch_list = []
        self.import_list = []

    def ontology(self):
        return self._ontology

    def connect_ontology(self, ontology):
        self._ontology = ontology

    def get_label_count(self):
        return self.labels

    def batches(self):
        return list(self.batch_list)

    def get_mal_prediction_imports(self):
        return list(self.import_list)


def fake_dataset(name, description=DATASET_DESCRIPTION):
    return SimpleNamespace(name=name, description=description, uid=f"dataset-{name}", iam_integration=lambda: None)


class FakeClient:
    """A workspace an administrator bootstrapped: each form's project and dataset exist, no form yet."""

    def __init__(self, projects=None, datasets=None, ontologies=()):
        self.projects = projects if projects is not None else [FakeProject(t.project_name) for t in TARGETS.values()]
        self.datasets = datasets if datasets is not None else [fake_dataset(t.dataset_name) for t in TARGETS.values()]
        self.ontologies = list(ontologies)
        self.created = []
        self.rows = {}
        self.unprocessed, self.queries = set(), []

    def execute(self, query, params):
        """The processing check `create_batch` waits on, the only query the uploader sends itself."""
        self.queries.append(list(params["globalKeys"]))
        processed = not self.unprocessed & set(params["globalKeys"])
        return {"queryAllDataRowsHaveBeenProcessed": {"allDataRowsHaveBeenProcessed": processed}}

    def get_data_row_ids_for_global_keys(self, keys):
        """As the SDK: an empty string in the place of a key Labelbox does not have, named in `errors`."""
        return {"results": [key if key in self.rows else "" for key in keys],
                "errors": [{"global_key": key, "error": "Data Row not found"} for key in keys if key not in self.rows]}

    def get_data_row(self, uid):
        self.rows[uid].global_key = uid
        return self.rows[uid]

    def get_datasets(self, where=None):
        return list(self.datasets)

    def get_projects(self, where=None):
        return list(self.projects)

    def get_ontologies(self, name_contains):
        return [ontology for ontology in self.ontologies if name_contains in ontology.name]

    def create_ontology(self, name, form, media_type):
        self.created.append(("form", name))
        ontology = SimpleNamespace(name=name, uid=f"ontology-{name}", normalized=copy.deepcopy(form))
        self.ontologies.append(ontology)
        return ontology

    def create_project(self, **_):
        raise AssertionError("created a project")

    def create_dataset(self, **_):
        raise AssertionError("created a dataset")

    def project(self, form):
        return next(p for p in self.projects if p.name == TARGETS[form].project_name)

    def dataset(self, form):
        return next(d for d in self.datasets if d.name == TARGETS[form].dataset_name)


class OfflineApi(LabelboxUploadApi):
    """The SDK adapter with data-row lookups served by the fake client, so no SDK is needed."""

    def _data_row(self, key):
        return self.client.rows.get(key)


def sdk_api(client, sleep=lambda _seconds: None):
    field = SimpleNamespace(name="name")
    return OfflineApi(client, project_type=field, dataset_type=field, media_type="video", targets=TARGETS,
                      sleep=sleep)


FORMS = (COLUMN_REVIEW, VIEW_TYPE_REVIEW)


class WorkspaceTests(unittest.TestCase):
    def test_the_workspaces_share_forms_and_nothing_else(self):
        test, pilot = WORKSPACES["test"], WORKSPACES["pilot"]
        for form in FORMS:
            self.assertEqual(test[form].ontology_name, pilot[form].ontology_name)
            self.assertNotEqual(test[form].project_name, pilot[form].project_name)
            self.assertNotEqual(test[form].dataset_name, pilot[form].dataset_name)
        names = [t.project_name for w in WORKSPACES.values() for t in w.values()]
        self.assertEqual(len(names), len(set(names)))

    def test_uses_the_bootstrapped_projects_and_creates_only_the_forms(self):
        client = FakeClient()
        workspace = sdk_api(client).ensure_workspace(FORMS, create=True)

        self.assertEqual(client.created, [("form", TARGETS[form].ontology_name) for form in FORMS])
        self.assertEqual(TARGETS[COLUMN_REVIEW].ontology_name, "DeepECHO column review v5")
        for form in FORMS:
            self.assertEqual(workspace.projects[form].ontology().name, TARGETS[form].ontology_name)
            self.assertIs(workspace.datasets[form], client.dataset(form))
        sdk_api(client).ensure_workspace(FORMS, create=True)
        self.assertEqual(len(client.created), 2)

    def test_the_column_review_goes_to_the_pilot_project(self):
        self.assertEqual(TARGETS[COLUMN_REVIEW].project_name, "RADAR Caption Pilot")
        self.assertEqual(TARGETS[COLUMN_REVIEW].dataset_name, "RADAR Caption Pilot Dataset")

    def test_a_missing_project_names_the_bootstrap_command(self):
        client = FakeClient(projects=[FakeProject(TARGETS[COLUMN_REVIEW].project_name)])
        with self.assertRaisesRegex(UploadError, "create_pilot_project.py --project-name"):
            sdk_api(client).ensure_workspace(FORMS, create=True)
        self.assertEqual(client.created, [])
        sdk_api(client).ensure_workspace([COLUMN_REVIEW], create=True)  # the other form can go ahead.

    def test_refuses_resources_the_bootstrap_did_not_make(self):
        other_project = FakeClient(projects=[FakeProject(t.project_name, description="someone else's")
                                             for t in TARGETS.values()])
        with self.assertRaisesRegex(UploadError, "not a pilot video project"):
            sdk_api(other_project).ensure_workspace(FORMS, create=True)
        other_dataset = FakeClient(datasets=[fake_dataset(t.dataset_name, "someone else's") for t in TARGETS.values()])
        with self.assertRaisesRegex(UploadError, "not an unconnected pilot dataset"):
            sdk_api(other_dataset).ensure_workspace(FORMS, create=True)

    def test_refuses_a_form_that_differs_from_the_committed_one(self):
        form = build_form()
        form["classifications"] = form["classifications"][1:]
        ontology = SimpleNamespace(name=TARGETS[COLUMN_REVIEW].ontology_name, uid="old", normalized=form)
        client = FakeClient(ontologies=[ontology])
        with self.assertRaisesRegex(UploadError, "differs from the committed form"):
            sdk_api(client).ensure_workspace(FORMS, create=True)
        self.assertEqual(client.created, [])

    def test_refuses_a_project_with_another_form(self):
        other = SimpleNamespace(name="another form", uid="other", normalized={"tools": [], "classifications": [{}]})
        client = FakeClient()
        client.project(COLUMN_REVIEW)._ontology = other
        with self.assertRaisesRegex(UploadError, "uses another form"):
            sdk_api(client).ensure_workspace(FORMS, create=True)

    def test_replace_form_gives_an_emptied_project_the_committed_form(self):
        old = SimpleNamespace(name="DeepECHO column review v2", uid="v2",
                              normalized={"tools": [], "classifications": [{}]})
        client = FakeClient()
        project = client.project(COLUMN_REVIEW)
        project._ontology = old
        project.batch_list.append(SimpleNamespace(name="round 1"))
        with self.assertRaisesRegex(UploadError, "still has batches or labels"):
            sdk_api(client).ensure_workspace([COLUMN_REVIEW], create=True, replace_form=True)
        project.batch_list.clear()
        project.labels = 1
        with self.assertRaisesRegex(UploadError, "still has batches or labels"):
            sdk_api(client).ensure_workspace([COLUMN_REVIEW], create=True, replace_form=True)
        self.assertIs(project.ontology(), old)
        project.labels = 0

        sdk_api(client).ensure_workspace([COLUMN_REVIEW], create=True, replace_form=True)

        self.assertEqual(project.ontology().name, TARGETS[COLUMN_REVIEW].ontology_name)

    def test_replaces_an_empty_default_form_without_labels(self):
        empty = SimpleNamespace(name="default", uid="empty", normalized={"tools": [], "classifications": []})
        client = FakeClient()
        client.project(COLUMN_REVIEW)._ontology = empty

        sdk_api(client).ensure_workspace([COLUMN_REVIEW], create=True)

        self.assertEqual(client.project(COLUMN_REVIEW).ontology().name, TARGETS[COLUMN_REVIEW].ontology_name)

    def test_lookup_alone_creates_and_connects_nothing(self):
        client = FakeClient()
        workspace = sdk_api(client).ensure_workspace(FORMS, create=False)

        self.assertEqual(client.created, [])
        self.assertEqual(workspace.ontologies, {COLUMN_REVIEW: None, VIEW_TYPE_REVIEW: None})
        self.assertIsNone(client.project(COLUMN_REVIEW).ontology())


class FakeTask:
    status = "COMPLETE"
    errors = []

    def wait_till_done(self):
        return None


class SdkPayloadTests(unittest.TestCase):
    def test_upload_sends_each_copy_under_its_key_to_its_forms_dataset(self):
        uploaded, sent = [], {}
        client = SimpleNamespace(upload_file=lambda path: uploaded.append(path) or "https://uploads.example.invalid/x")
        datasets = {form: SimpleNamespace(create_data_rows=lambda rows, form=form: sent.setdefault(form, rows)
                                          and FakeTask()) for form in FORMS}
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
            sdk_api(client).upload_rows(Workspace(datasets, {}, {}), plan.rows)

        self.assertEqual([Path(path).name for path in uploaded], [f"{row.global_key}.mp4" for row in plan.rows])
        self.assertEqual([row["global_key"] for row in sent[COLUMN_REVIEW]], [A4C, COLOR])
        self.assertEqual([row["global_key"] for row in sent[VIEW_TYPE_REVIEW]], [OTHER])
        self.assertTrue(all(row["external_id"] == row["global_key"] for rows in sent.values() for row in rows))
        self.assertEqual(sent[VIEW_TYPE_REVIEW][0]["attachments"], [NOTICE])
        self.assertNotIn(folder, json.dumps(sent))

    def test_upload_refuses_a_copy_changed_after_the_checks(self):
        client = SimpleNamespace(upload_file=lambda path: self.fail("uploaded a changed copy"))
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
            plan.rows[0].path.write_bytes(b"changed")
            with self.assertRaisesRegex(UploadError, "changed after the checks"):
                sdk_api(client).upload_rows(Workspace({}, {}, {}), plan.rows)

    def test_existing_rows_must_be_in_their_forms_dataset(self):
        client = FakeClient()
        workspace = sdk_api(client).ensure_workspace(FORMS, create=False)
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        client.rows[A4C] = SimpleNamespace(dataset=lambda: client.dataset(COLUMN_REVIEW))
        self.assertEqual(sdk_api(client).existing_global_keys(workspace, plan.rows), {A4C})
        client.rows[OTHER] = SimpleNamespace(dataset=lambda: client.dataset(COLUMN_REVIEW))
        with self.assertRaisesRegex(UploadError, "belongs to another dataset"):
            sdk_api(client).existing_global_keys(workspace, plan.rows)

    def test_the_lookup_asks_for_a_chunk_of_keys_at_a_time(self):
        client = FakeClient()
        keys = [f"key-{index}" for index in range(LOOKUP_CHUNK + 1)]
        client.rows[keys[-1]] = SimpleNamespace()
        asked = []
        lookup = client.get_data_row_ids_for_global_keys
        client.get_data_row_ids_for_global_keys = lambda chunk: asked.append(len(chunk)) or lookup(chunk)
        self.assertEqual(sdk_api(client)._lookup(keys), {keys[-1]: keys[-1]})
        self.assertEqual(asked, [LOOKUP_CHUNK, 1])

    def test_the_lookup_reads_a_result_without_the_empty_places(self):
        result = {"results": ["id-b"], "errors": [{"global_key": "a", "error": "Data Row not found"}]}
        client = SimpleNamespace(get_data_row_ids_for_global_keys=lambda chunk: result)
        self.assertEqual(sdk_api(client)._lookup(["a", "b"]), {"b": "id-b"})

    def test_a_lookup_that_does_not_add_up_stops_the_run(self):
        result = {"results": ["id-a", "id-b"], "errors": [{"global_key": "a", "error": "Data Row not found"}]}
        client = SimpleNamespace(get_data_row_ids_for_global_keys=lambda chunk: result)
        with self.assertRaisesRegex(UploadError, "does not add up"):
            sdk_api(client)._lookup(["a", "b"])

    def test_a_failed_lookup_is_repeated_then_reported(self):
        calls, waits = [], []

        def fails(times):
            def lookup(chunk):
                calls.append(chunk)
                if len(calls) <= times:
                    raise RuntimeError("Job dataRowsForGlobalKeys failed.")
                return {"results": ["id-a"], "errors": []}
            return SimpleNamespace(get_data_row_ids_for_global_keys=lookup)

        self.assertEqual(sdk_api(fails(len(LOOKUP_WAITS)), sleep=waits.append)._lookup(["a"]), {"a": "id-a"})
        self.assertEqual(waits, list(LOOKUP_WAITS))
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "failed"):
            sdk_api(fails(len(LOOKUP_WAITS) + 1), sleep=waits.append)._lookup(["a"])
        self.assertEqual(len(calls), len(LOOKUP_WAITS) + 1)

    def test_a_row_of_another_key_stops_the_run(self):
        client = FakeClient()
        workspace = sdk_api(client).ensure_workspace(FORMS, create=False)
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        client.rows[A4C] = SimpleNamespace(dataset=lambda: client.dataset(COLUMN_REVIEW))
        client.get_data_row = lambda uid: SimpleNamespace(global_key=OTHER, dataset=client.rows[uid].dataset)
        with self.assertRaisesRegex(UploadError, "data row of another"):
            sdk_api(client).existing_global_keys(workspace, plan.rows)

    def test_rows_are_created_a_group_at_a_time_so_a_rerun_keeps_the_groups_done(self):
        created = []

        def create_data_rows(rows):
            created.append(len(rows))
            task = FakeTask()
            if len(created) == 2:
                task.status = "FAILED"
            return task

        client = SimpleNamespace(upload_file=lambda path: "url")
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
            row = plan.rows[0]
            rows = [replace(row, global_key=f"key-{index}") for index in range(UPLOAD_CHUNK + 1)]
            workspace = Workspace({row.form: SimpleNamespace(create_data_rows=create_data_rows)}, {}, {})
            with self.assertRaisesRegex(UploadError, "Data-row creation failed"), \
                    mock.patch("sys.__stdout__", io.StringIO()) as shown:
                sdk_api(client).upload_rows(workspace, rows)
        self.assertEqual(created, [UPLOAD_CHUNK, 1])
        self.assertEqual(shown.getvalue(), f"[upload] {UPLOAD_CHUNK}/{UPLOAD_CHUNK + 1} clips sent\n")

    def test_a_failed_row_is_named_without_its_url(self):
        url = "https://storage.example.invalid/clip"

        class FailedTask(FakeTask):
            errors = [{"message": f"Command '['ffprobe', '-v', 'quiet', '{url}']' returned non-zero exit status 1.",
                       "failedDataRows": [{"globalKey": COLOR, "rowData": url}]}]

        client = SimpleNamespace(upload_file=lambda path: url)
        datasets = {form: SimpleNamespace(create_data_rows=lambda rows: FailedTask()) for form in FORMS}
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
            with self.assertRaises(UploadError) as raised:
                sdk_api(client).upload_rows(Workspace(datasets, {}, {}), plan.rows)

        message = str(raised.exception)
        self.assertIn(f"failed for 1 of 2 rows ({COLOR})", message)
        self.assertIn("exit status 1", message)
        self.assertNotIn("storage.example.invalid", message)

    def test_export_reads_the_rows_from_the_stream_not_the_result_url(self):
        rows = [exported(A4C), exported(OTHER)]

        class StreamedExport:
            status = "COMPLETE"
            result = "https://storage.example.invalid/export-result.ndjson"  # what `result` holds for this task.

            def wait_till_done(self):
                return None

            def has_errors(self):
                return False

            def has_result(self):
                return True

            def get_buffered_stream(self):
                return iter([SimpleNamespace(json=row) for row in rows])

        asked = []
        project = SimpleNamespace(export=lambda params: asked.append(params) or StreamedExport())

        self.assertEqual(LabelboxUploadApi.export_rows(project), rows)
        self.assertTrue(asked[0]["label_details"] and asked[0]["performance_details"])  # M7 reads the latter.

        failed = StreamedExport()
        failed.has_errors = lambda: True
        with self.assertRaisesRegex(UploadError, "export failed"):
            LabelboxUploadApi.export_rows(SimpleNamespace(export=lambda params: failed))

    def test_batches_are_created_reused_and_replaced_only_without_labels(self):
        batches, deleted = [], []

        def create_batch(name, global_keys):
            batch = SimpleNamespace(name=name, size=len(global_keys))
            batch.delete = lambda: (deleted.append(name), batches.remove(batch))
            batches.append(batch)

        project = SimpleNamespace(batches=lambda: list(batches), create_batch=create_batch, get_label_count=lambda: 0)
        plan = {f"{BATCH_PREFIX} study": [A4C, COLOR]}

        self.assertEqual(LabelboxUploadApi.ensure_batches(project, plan), 1)
        self.assertEqual(LabelboxUploadApi.ensure_batches(project, plan), 0)
        self.assertEqual(LabelboxUploadApi.ensure_batches(project, {f"{BATCH_PREFIX} study": [A4C]}), 1)
        self.assertEqual(deleted, [f"{BATCH_PREFIX} study"])
        project.get_label_count = lambda: 1
        with self.assertRaisesRegex(UploadError, "submitted labels"):
            LabelboxUploadApi.ensure_batches(project, plan)

    @unittest.skipUnless(importlib.util.find_spec("labelbox"), "Labelbox SDK not installed")
    def test_prelabels_are_imported_by_schema_id(self):
        created = []

        class Job:
            state = SimpleNamespace(value="FINISHED")
            errors = []

            def wait_till_done(self):
                return None

        class PredictionImport:
            @classmethod
            def create_from_objects(cls, **kwargs):
                created.append(kwargs)
                return Job()

        project = SimpleNamespace(uid="project", get_mal_prediction_imports=lambda: [],
                                  enable_model_assisted_labeling=lambda enabled: self.assertTrue(enabled))
        workspace = Workspace({}, {COLUMN_REVIEW: project}, {COLUMN_REVIEW: SimpleNamespace(normalized=server_form())})
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        with mock.patch("labelbox.schema.annotation_import.MALPredictionImport", PredictionImport):
            self.assertTrue(sdk_api(None).ensure_prelabels(workspace, list(plan.candidates.values())))

        self.assertEqual(created[0]["name"], PREDICTIONS_NAME)
        predictions = created[0]["predictions"]
        self.assertEqual(len(predictions), sum(len(prelabels(c)) for c in plan.candidates.values()))
        self.assertTrue(all("schemaId" in p and "name" not in p for p in predictions))
        self.assertEqual({p["dataRow"]["globalKey"] for p in predictions}, {A4C, COLOR})


class UnprocessedRowTests(unittest.TestCase):
    """Rows Labelbox created but never processed (it could not read the video), found before batching."""

    def setUp(self):
        self.client, self.deleted = FakeClient(), []
        for key in (A4C, COLOR):
            self.client.rows[key] = SimpleNamespace(labels=lambda: [], delete=lambda key=key: self.deleted.append(key))

    def test_processed_rows_cost_one_request_and_nothing_is_deleted(self):
        self.assertEqual(sdk_api(self.client).remove_unprocessed({COLOR, A4C}), set())
        self.assertEqual(sdk_api(self.client).remove_unprocessed(set()), set())

        self.assertEqual(self.client.queries, [sorted([A4C, COLOR])])
        self.assertEqual(self.deleted, [])

    def test_an_unprocessed_row_is_deleted_so_that_it_is_uploaded_again(self):
        self.client.unprocessed.add(COLOR)

        self.assertEqual(sdk_api(self.client).remove_unprocessed({A4C, COLOR}), {COLOR})
        self.assertEqual(self.deleted, [COLOR])

    def test_a_labelled_unprocessed_row_stops_the_run(self):
        self.client.unprocessed.add(COLOR)
        self.client.rows[COLOR].labels = lambda: ["a label"]

        with self.assertRaises(UploadError) as raised:
            sdk_api(self.client).remove_unprocessed({A4C, COLOR})
        self.assertIn(f"never processed 1 labelled rows of this folder ({COLOR})", str(raised.exception))
        self.assertEqual(self.deleted, [])


class OperationNotAllowedException(Exception):
    """Named like the SDK's, which the uploader recognises by name."""


class CleanupTests(unittest.TestCase):
    """What `--delete` finds and removes in a workspace that also holds the pilot's own work."""

    def setUp(self):
        self.upload()

    def upload(self, **folder):
        """A workspace holding this folder's upload (a workflow test's by default) and other work."""
        self.events, self.sleeps = [], []
        self.client = FakeClient()
        self.plan = read_plan(make_folder(Path(tempfile.mkdtemp()), **folder))
        for form in FORMS:
            project = self.client.project(form)
            for name in [*self.plan.batches(form), "pilot study batch"]:
                project.batch_list.append(self.batch(project, name))
        column = self.client.project(COLUMN_REVIEW)
        for name in (self.plan.kind.predictions_name, "pilot prelabels"):
            item = SimpleNamespace(name=name)
            item.delete = lambda item=item: self.events.append(("delete import", item.name))
            column.import_list.append(item)
        for row in self.plan.rows:
            data_row = SimpleNamespace(dataset=lambda form=row.form: self.client.dataset(form))
            data_row.delete = lambda key=row.global_key: self.events.append(("delete row", key))
            self.client.rows[row.global_key] = data_row

    def batch(self, project, name):
        batch = SimpleNamespace(name=name, refusals=[])
        batch.delete_labels = lambda: self.events.append(("delete labels", name))

        def delete():
            if batch.refusals:
                raise batch.refusals.pop(0)
            self.events.append(("delete batch", name))
            project.batch_list.remove(batch)

        batch.delete = delete
        return batch

    def cleanup(self, apply):
        api = sdk_api(self.client, sleep=self.sleeps.append)
        return api.cleanup(api.ensure_workspace(FORMS, create=False), self.plan, apply=apply)

    def test_a_pilot_upload_is_deleted_only_before_any_review(self):
        self.upload(keys=PILOT_KEYS, study=PILOT_STUDY)
        self.client.project(COLUMN_REVIEW).labels = 1

        self.assertEqual(self.cleanup(apply=False), {"study batches": 2, "prelabel imports": 1, "data rows": 3})
        with self.assertRaisesRegex(UploadError, "pilot projects hold submitted reviews"):
            self.cleanup(apply=True)
        self.assertEqual(self.events, [])

        self.client.project(COLUMN_REVIEW).labels = 0
        self.cleanup(apply=True)
        self.assertIn(("delete import", PILOT.predictions_name), self.events)
        self.assertEqual({name for kind, name in self.events if kind == "delete row"}, set(PILOT_KEYS))

    def test_a_workflow_test_is_deleted_even_after_reviews(self):
        self.client.project(COLUMN_REVIEW).labels = 1
        self.cleanup(apply=True)
        self.assertEqual(len([e for e in self.events if e[0] == "delete row"]), 3)

    def test_listing_counts_only_this_folders_work_and_deletes_nothing(self):
        self.assertEqual(self.cleanup(apply=False), {"study batches": 2, "prelabel imports": 1, "data rows": 3})
        self.assertEqual(self.events, [])

    def test_deletes_labels_batches_import_then_rows_and_nothing_of_the_pilot(self):
        self.cleanup(apply=True)

        kinds = [kind for kind, _ in self.events]
        self.assertEqual(kinds, ["delete labels"] * 2 + ["delete batch"] * 2 + ["delete import"]
                         + ["delete row"] * 3)
        names = [name for _, name in self.events]
        self.assertNotIn("pilot study batch", names)
        self.assertNotIn("pilot prelabels", names)
        self.assertEqual({name for kind, name in self.events if kind == "delete row"}, {A4C, COLOR, OTHER})
        self.assertEqual(self.client.project(COLUMN_REVIEW).ontology(), None)  # forms are never touched.

    def refuse(self, errors):
        """The first test batch's next deletions raise these errors."""
        batch = next(b for b in self.client.project(COLUMN_REVIEW).batch_list if b.name != "pilot study batch")
        batch.refusals.extend(errors)
        return batch.name

    def test_waits_while_labelbox_is_still_deleting_a_batchs_labels(self):
        name = self.refuse([OperationNotAllowedException("You can't delete batches that have labels.")] * 2)

        self.cleanup(apply=True)

        self.assertEqual(self.sleeps, list(BATCH_DELETE_WAITS[:2]))
        self.assertIn(("delete batch", name), self.events)
        self.assertEqual(len([e for e in self.events if e[0] == "delete row"]), 3)

    def test_stops_before_the_rows_when_labelbox_keeps_refusing(self):
        self.refuse([OperationNotAllowedException("You can't delete batches that have labels.")]
                    * (len(BATCH_DELETE_WAITS) + 1))

        with self.assertRaises(StepFailed) as raised:
            self.cleanup(apply=True)

        self.assertEqual((raised.exception.step, raised.exception.kind),
                         ("deleting the study batches", "OperationNotAllowedException"))
        self.assertEqual(self.sleeps, list(BATCH_DELETE_WAITS))
        self.assertEqual([kind for kind, _ in self.events], ["delete labels"] * 2)

    def test_does_not_wait_on_other_errors(self):
        self.refuse([RuntimeError("server down")])

        with self.assertRaises(StepFailed) as raised:
            self.cleanup(apply=True)

        self.assertEqual(raised.exception.kind, "RuntimeError")
        self.assertEqual(self.sleeps, [])

    def test_a_rerun_after_deletion_finds_only_what_is_left(self):
        self.cleanup(apply=True)
        self.client.rows.clear()
        self.client.project(COLUMN_REVIEW).import_list = [i for i in self.client.project(COLUMN_REVIEW).import_list
                                                         if i.name != PREDICTIONS_NAME]

        self.assertEqual(self.cleanup(apply=False), {"study batches": 0, "prelabel imports": 0, "data rows": 0})

    def test_refuses_to_delete_a_key_found_in_another_dataset(self):
        self.client.rows[OTHER] = SimpleNamespace(dataset=lambda: fake_dataset("someone else's dataset"))
        with self.assertRaisesRegex(UploadError, "belongs to another dataset"):
            self.cleanup(apply=True)
        self.assertEqual(self.events, [])


class ExportTests(unittest.TestCase):
    def test_scores_both_forms_and_keeps_unreviewed_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        view_type = [radio("input_type", "cine_loop", [radio("view", "A4C"), radio("modality", "bmode")]),
                     radio("identifier_visible", "no")]
        summary = summarize_export({
            COLUMN_REVIEW: [exported(A4C, column_review_label(plan.candidates[A4C])), exported(COLOR)],
            VIEW_TYPE_REVIEW: [exported(OTHER, view_type)],
        }, plan)

        status = {item["global_key"]: item["status"] for item in summary["items"]}
        self.assertEqual(status, {A4C: "valid", COLOR: "unreviewed", OTHER: "valid"})
        self.assertNotIn("source_text", json.dumps(summary))
        self.assertNotIn("Dysfonction", json.dumps(summary, ensure_ascii=False))
        other = next(item for item in summary["items"] if item["global_key"] == OTHER)
        self.assertEqual(other["answers"]["view"], "A4C")

    def test_answers_are_keyed_by_question_id_not_display_text(self):
        label = {"annotations": {"classifications": [
            radio("input_type", "cine_loop", [radio("view", "A2C"), radio("modality", "color_flow")]),
            radio("identifier_visible", "no"),
            {"name": "Comments (no patient details)", "value": "comments", "text_answer": {"content": "fine"}},
            checklist("visible_targets", [answer("mitral"), answer("la")]),
        ]}}

        self.assertEqual(_answers_from_label(label), {
            "input_type": "cine_loop", "view": "A2C", "modality": "color_flow", "identifier_visible": "no",
            "comments": "fine", "visible_targets": ["mitral", "la"]})

    def test_incomplete_reviews_are_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        summary = summarize_export({VIEW_TYPE_REVIEW: [exported(OTHER, [radio("input_type", "cine_loop")])]}, plan)

        self.assertEqual(summary["items"][0]["status"], "invalid")
        self.assertTrue(summary["items"][0]["problems"])

    def test_leaves_out_the_pilots_own_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        summary = summarize_export({COLUMN_REVIEW: [exported("radar-pilot-" + "e" * 24), exported(A4C)]}, plan)

        self.assertEqual([item["global_key"] for item in summary["items"]], [A4C])

    def test_names_each_scored_label_and_its_time_to_create(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        timed = exported(A4C, column_review_label(plan.candidates[A4C]))
        label = timed["projects"]["project"]["labels"][0]
        label.update(id="label-a4c", performance_details={"seconds_to_create": 95, "seconds_to_review": 0})
        untimed = exported(COLOR, column_review_label(plan.candidates[COLOR]))

        summary = summarize_export({COLUMN_REVIEW: [timed, untimed]}, plan)
        items = {item["global_key"]: item for item in summary["items"]}

        self.assertEqual((items[A4C]["label_id"], items[A4C]["seconds_to_create"]), ("label-a4c", 95))
        self.assertEqual((items[COLOR]["label_id"], items[COLOR]["seconds_to_create"]), (None, None))

    def test_refuses_a_row_found_in_the_other_forms_project(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = read_plan(make_folder(Path(folder)))
        with self.assertRaisesRegex(UploadError, "other form's project"):
            summarize_export({COLUMN_REVIEW: [exported(OTHER)]}, plan)


class KeptExportTests(unittest.TestCase):
    """Every export is kept unchanged next to its summary and never overwritten (docs/radar/pilot_metrics_v2.md)."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        (self.folder / "upload").mkdir()
        self.plan = read_plan(make_folder(self.folder / "upload"))
        self.rows = {COLUMN_REVIEW: [exported(A4C, column_review_label(self.plan.candidates[A4C])), exported(COLOR)],
                     VIEW_TYPE_REVIEW: [exported(OTHER)]}
        self.exported = []
        self.api = SimpleNamespace(
            ensure_workspace=lambda forms, create: Workspace({}, {form: form for form in forms}, {}),
            export_rows=lambda project: self.exported.append(project) or self.rows[project])

    def tearDown(self):
        import shutil

        shutil.rmtree(self.folder)

    def test_keeps_each_forms_export_as_received_and_records_it_in_the_summary(self):
        output = self.folder / "exports" / "session_01.json"

        export_summary(self.api, self.plan, output)

        summary = json.loads(output.read_text())
        for form in (COLUMN_REVIEW, VIEW_TYPE_REVIEW):
            kept = output.with_name(f"session_01.{form}.export.ndjson")
            self.assertEqual([json.loads(line) for line in kept.read_text().splitlines()], self.rows[form])
            self.assertEqual(summary["exports"][form], {"file": kept.name, "sha256": sha256(kept),
                                                        "rows": len(self.rows[form])})
            self.assertEqual(stat.S_IMODE(kept.stat().st_mode), 0o600)

    def test_never_overwrites_an_earlier_export(self):
        output = self.folder / "session_01.json"
        export_summary(self.api, self.plan, output)
        before = {path.name: path.read_bytes() for path in self.folder.glob("session_01*")}

        with self.assertRaisesRegex(UploadError, "every export is kept"):
            export_summary(self.api, self.plan, output)
        self.assertEqual({path.name: path.read_bytes() for path in self.folder.glob("session_01*")}, before)
        self.assertEqual(len(self.exported), 2)  # the refused run exported nothing.

    def test_refuses_to_keep_an_export_in_the_repository(self):
        with self.assertRaisesRegex(UploadError, "outside the repository"):
            export_summary(self.api, self.plan, Path(__file__).resolve().parent / "session_01.json")
        self.assertEqual(self.exported, [])


def make_view_folder(root: Path, views=(("a", "PLAX_ZOOM"), ("b", "PSAX"))) -> Path:
    """An upload folder of the view relabelling set: `views` is each clip's key ending and predicted view."""
    (root / CLIPS).mkdir()
    (root / ITEMS).mkdir()
    rows, predicted = [], []
    for char, view in views:
        key = VIEW_KEY_PREFIX + char * 24
        path = root / CLIPS / f"{key}.mp4"
        path.write_bytes(f"video {key}".encode())
        rows.append({"global_key": key, "form": VIEW_REVIEW, "study_key": VIEW_STUDY_KEY_PREFIX + "d" * 24,
                     "copy_sha256": sha256(path)})
        predicted.append({"global_key": key, "view": view})
    (root / ITEMS / "candidates.json").write_text("[]", encoding="utf-8")
    write_csv(root / ITEMS / "view_type_items.csv", [], ["global_key"])
    write_csv(root / ITEMS / "view_items.csv", predicted, ["global_key", "view"])
    write_csv(root / ITEMS / "global_keys.csv", rows, ["global_key", "form", "study_key", "copy_sha256"])
    return root


class ViewRelabelTests(unittest.TestCase):
    ZOOM, LEVEL = VIEW_KEY_PREFIX + "a" * 24, VIEW_KEY_PREFIX + "b" * 24

    def plan(self, folder, **kwargs):
        return read_plan(make_view_folder(Path(folder), **kwargs))

    def test_a_view_folder_goes_to_its_own_project_in_one_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
        self.assertEqual(plan.kind, VIEW_RELABEL)
        self.assertEqual(plan.forms(), [VIEW_REVIEW])
        self.assertEqual(len(plan.batches(VIEW_REVIEW)), 1)
        self.assertEqual(set(WORKSPACES[plan.kind.workspace]), {VIEW_REVIEW})

    def test_the_preview_shows_a_prefill_for_every_clip_but_psax(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
        rows = {row["global_key"]: row for row in preview(plan, WORKSPACES["view_relabel"])["rows"]}
        self.assertEqual(rows[self.ZOOM]["prelabel_records"], 1)
        self.assertEqual(rows[self.LEVEL]["prelabel_records"], 0)

    def test_a_prediction_the_form_does_not_offer_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(UploadError, "not a choice"):
                self.plan(folder, views=(("a", "A9C"),))

    def test_clips_without_a_predicted_view_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            make_view_folder(Path(folder))
            write_csv(Path(folder) / ITEMS / "view_items.csv", [], ["global_key", "view"])
            with self.assertRaisesRegex(UploadError, "view_review items"):
                read_plan(Path(folder))

    def test_a_folder_prepared_without_prefill_uploads_and_batches_but_imports_nothing(self):
        calls = []

        class Api(FakeApi):
            def ensure_prelabels(self, workspace, candidates, *, name, refresh=False, form=COLUMN_REVIEW):
                calls.append(form)
                return True

        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder, views=(("a", ""), ("b", "")))
            rows = preview(plan, WORKSPACES["view_relabel"])["rows"]
            result = ensure_upload(Api(), plan)
        self.assertIsNone(plan.prelabel_form())
        self.assertEqual([row["prelabel_records"] for row in rows], [0, 0])
        self.assertEqual((calls, result.prelabels_imported, result.rows), ([], False, 2))

    def test_a_folder_without_prefill_is_refused_while_an_import_of_its_name_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder, views=(("a", ""), ("b", "")))
        api = FakeApi()
        api.import_names = [plan.predictions_name]  # the same batch, uploaded earlier with prefill
        with self.assertRaisesRegex(UploadError, "holds a prelabel import of its name"):
            ensure_upload(api, plan)
        self.assertEqual((api.uploaded, api.batches), ([], {}))  # refused before any change
        api.import_names = [VIEW_RELABEL.predictions_name + ", batch 2"]  # another batch's import
        self.assertEqual(ensure_upload(api, plan).rows, 2)

    def test_the_import_count_reads_the_imports_of_that_name_in_that_project(self):
        imports = [SimpleNamespace(name=name) for name in ("mine", "other", "mine")]
        project = SimpleNamespace(get_mal_prediction_imports=lambda: list(imports))
        workspace = Workspace({}, {VIEW_REVIEW: project}, {})
        self.assertEqual(sdk_api(None).prelabel_imports(workspace, VIEW_REVIEW, "mine"), 2)
        self.assertEqual(sdk_api(None).prelabel_imports(workspace, VIEW_REVIEW, "none"), 0)

    def test_the_upload_imports_the_views_into_the_view_project(self):
        calls = []

        class Api(FakeApi):
            def ensure_prelabels(self, workspace, candidates, *, name, refresh=False, form=COLUMN_REVIEW):
                calls.append((form, name, [dict(c) for c in candidates]))
                return True

        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
            result = ensure_upload(Api(), plan)
        self.assertTrue(result.prelabels_imported)
        form, name, items = calls[0]
        self.assertEqual((form, name), (VIEW_REVIEW, VIEW_RELABEL.predictions_name))
        self.assertEqual(items, [{"global_key": self.ZOOM, "view": "PLAX_ZOOM"},
                                 {"global_key": self.LEVEL, "view": "PSAX"}])

    @unittest.skipUnless(importlib.util.find_spec("labelbox"), "Labelbox SDK not installed")
    def test_the_views_are_imported_by_schema_id_and_psax_opens_empty(self):
        created = []

        class Job:
            state, errors = None, []

            def wait_till_done(self):
                return None

        class PredictionImport:
            @classmethod
            def create_from_objects(cls, **kwargs):
                created.append(kwargs)
                return Job()

        form = copy.deepcopy(view_review.build_form())
        for number, question in enumerate(form["classifications"]):
            question["featureSchemaId"] = f"q{number}"
            for choice, option in enumerate(question["options"]):
                option["featureSchemaId"] = f"q{number}.o{choice}"
        project = SimpleNamespace(uid="project", get_mal_prediction_imports=lambda: [],
                                  enable_model_assisted_labeling=lambda enabled: self.assertTrue(enabled))
        workspace = Workspace({}, {VIEW_REVIEW: project}, {VIEW_REVIEW: SimpleNamespace(normalized=form)})
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
        with mock.patch("labelbox.schema.annotation_import.MALPredictionImport", PredictionImport):
            self.assertTrue(sdk_api(None).ensure_prelabels(workspace, plan.prelabel_items(), form=VIEW_REVIEW))

        predictions = created[0]["predictions"]
        self.assertEqual([p["dataRow"]["globalKey"] for p in predictions], [self.ZOOM])
        self.assertTrue(all("schemaId" in p and "name" not in p for p in predictions))

    def test_the_summary_keeps_the_prediction_next_to_the_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
        summary = summarize_export({VIEW_REVIEW: [exported(self.ZOOM, [radio("view", "PLAX_ZOOM_AV")]),
                                                  exported(self.LEVEL, [radio("view", "unsure")])]}, plan)
        by_key = {item["global_key"]: item for item in summary["items"]}
        self.assertEqual((by_key[self.ZOOM]["predicted_view"], by_key[self.ZOOM]["answers"]["view"]),
                         ("PLAX_ZOOM", "PLAX_ZOOM_AV"))
        self.assertEqual({item["status"] for item in summary["items"]}, {"valid"})

    def test_an_invalid_review_and_a_comment_are_both_printed(self):
        comment = {"name": "Comments", "value": "comments", "text_answer": {"content": "a name in the corner"}}
        with tempfile.TemporaryDirectory() as folder:
            plan = self.plan(folder)
        summary = summarize_export({VIEW_REVIEW: [exported(self.ZOOM, [radio("view", "PLAX"), comment]),
                                                  exported(self.LEVEL, [radio("view", "PSAX")])]}, plan)
        lines = flagged_reviews(summary)
        self.assertEqual(len(lines), 2)
        self.assertIn("Unknown or duplicate selected value", next(line for line in lines if self.LEVEL in line))
        self.assertIn("comment to read", next(line for line in lines if self.ZOOM in line))
        self.assertNotIn("a name in the corner", "".join(lines))


class MainTests(unittest.TestCase):
    def run_main(self, *args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(args), **kwargs)
        return code, out.getvalue(), err.getvalue()

    def test_dry_run_writes_the_private_preview_and_makes_no_client(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, _ = self.run_main("--folder", folder, environ={},
                                         api_factory=lambda _key: self.fail("made a client in a dry run"))
            mode = stat.S_IMODE((Path(folder) / PREVIEW).stat().st_mode)
            sent = json.loads((Path(folder) / PREVIEW).read_text())

        self.assertEqual(code, 0)
        self.assertIn("no Labelbox requests", out)
        self.assertEqual(mode, 0o600)
        self.assertEqual(sent["forms"][COLUMN_REVIEW]["project"], "RADAR Workflow Test - column review")
        self.assertEqual(len(sent["rows"]), 3)

    def test_a_pilot_folder_goes_to_the_pilot_projects(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder), keys=PILOT_KEYS, study=PILOT_STUDY)
            for workspace in ([], ["--workspace", "pilot"]):
                code, out, _ = self.run_main("--folder", folder, *workspace, environ={})
                sent = json.loads((Path(folder) / PREVIEW).read_text())
                self.assertEqual(code, 0)
                self.assertIn("of a pilot folder, for the pilot projects", out)
                self.assertEqual(sent["forms"][COLUMN_REVIEW]["project"], "RADAR Caption Pilot")
                self.assertTrue(sent["rows"][0]["batch"].startswith("RADAR pilot study "))

    def test_a_folder_is_refused_in_the_other_workspace(self):
        for keys, study, workspace in (((A4C, COLOR, OTHER), STUDY, "pilot"), (PILOT_KEYS, PILOT_STUDY, "test")):
            with tempfile.TemporaryDirectory() as folder:
                make_folder(Path(folder), keys=keys, study=study)
                code, _, err = self.run_main("--folder", folder, "--workspace", workspace, "--apply",
                                             environ={"LABELBOX_API_KEY": "key"},
                                             api_factory=lambda _key: self.fail("made a client"))
                self.assertFalse((Path(folder) / PREVIEW).exists())
            self.assertEqual(code, 1)
            self.assertIn("workspace only", err)

    def test_form_limits_the_preview_and_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, _ = self.run_main("--folder", folder, "--form", COLUMN_REVIEW, environ={})
            sent = json.loads((Path(folder) / PREVIEW).read_text())
        self.assertEqual(code, 0)
        self.assertIn("2 column_review", out)
        self.assertEqual([row["global_key"] for row in sent["rows"]], [A4C, COLOR])

    def test_replace_form_goes_only_with_an_upload(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            for action in ([], ["--delete"], ["--delete", "--apply"]):
                with self.assertRaises(SystemExit):
                    self.run_main("--folder", folder, "--replace-form", *action, environ={})
            api = FakeApi()
            code, _, _ = self.run_main("--folder", folder, "--apply", "--replace-form",
                                       environ={"LABELBOX_API_KEY": "key"}, api_factory=lambda _key: api)
        self.assertEqual(code, 0)
        self.assertTrue(api.replace_form)

    def test_apply_and_delete_need_a_key(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            for action in (["--apply"], ["--delete"]):
                code, _, err = self.run_main("--folder", folder, *action, environ={})
                self.assertEqual(code, 2)
                self.assertIn("LABELBOX_API_KEY", err)

    def test_export_runs_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            with self.assertRaises(SystemExit):
                self.run_main("--folder", folder, "--apply", "--export-summary", f"{folder}/summary.json")

    def run_export(self, rows_of):
        """The output of `--export-summary`, each form's project exporting `rows_of(plan)[form]`."""
        api = FakeApi()
        with tempfile.TemporaryDirectory() as folder:
            rows = rows_of(read_plan(make_folder(Path(folder))))
            api.export_rows = lambda project: rows[project.removeprefix("project-")]
            code, out, _ = self.run_main("--folder", folder, "--export-summary", f"{folder}/summary.json",
                                         environ={"LABELBOX_API_KEY": "key"}, api_factory=lambda _key: api)
        self.assertEqual(code, 0)
        return out

    def test_the_export_summary_prints_each_review_to_send_back(self):
        def rows(plan):
            finding_unticked = column_review_label(plan.candidates[COLOR])
            children = finding_unticked[0]["radio_answer"]["classifications"]
            finding_unticked[0]["radio_answer"]["classifications"] = [item if item["value"] != "review_columns" else checklist("review_columns", []) for item in children]
            return {COLUMN_REVIEW: [exported(A4C, label_with_a_structure_unticked(plan.candidates[A4C])),
                                    exported(COLOR, finding_unticked)],
                    VIEW_TYPE_REVIEW: [exported(OTHER, [radio("input_type", "cine_loop")])]}

        out = self.run_export(rows)

        lines = dict(line.split(": ", 1) for line in out.splitlines() if line.startswith(TEST_KEY_PREFIX))
        self.assertEqual(set(lines), {A4C, COLOR, OTHER})
        self.assertRegex(lines[A4C], r"^\w+__structure_unticked; .+ is marked as not visible, but ")
        self.assertIn("mark it Incorrect and remove it instead", lines[COLOR])
        self.assertIn("Required review classification missing", lines[OTHER])
        self.assertIn("summary written; invalid: 3", out)

    def test_the_export_summary_prints_no_review_that_counts(self):
        view_type = [radio("input_type", "cine_loop", [radio("view", "A4C"), radio("modality", "bmode")]),
                     radio("identifier_visible", "no")]

        out = self.run_export(lambda plan: {
            COLUMN_REVIEW: [exported(A4C, column_review_label(plan.candidates[A4C])), exported(COLOR)],
            VIEW_TYPE_REVIEW: [exported(OTHER, view_type)]})

        self.assertFalse(any(key in out for key in (A4C, COLOR, OTHER)))
        self.assertIn("summary written; unreviewed: 1, valid: 2", out)

    def test_failures_print_only_their_type(self):
        def failing(_key):
            raise RuntimeError(f"secret-key at {folder}/local/path")

        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, err = self.run_main("--folder", folder, "--apply", environ={"LABELBOX_API_KEY": "secret-key"},
                                           api_factory=failing)
        self.assertEqual(code, 1)
        self.assertIn("RuntimeError", err)
        self.assertNotIn("secret-key", out + err)
        self.assertNotIn("local/path", out + err)

    def test_a_refused_step_is_named_without_the_server_message(self):
        class AuthorizationError(Exception):
            pass

        class NoForms(FakeClient):
            def create_ontology(self, name, form, media_type):
                raise AuthorizationError("secret-server-detail")

        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, err = self.run_main("--folder", folder, "--apply", environ={"LABELBOX_API_KEY": "key"},
                                           api_factory=lambda _key: sdk_api(NoForms()))
        self.assertEqual(code, 1)
        self.assertIn("while creating the form 'DeepECHO column review v5' (AuthorizationError)", err)
        self.assertIn("not allowed", err)
        self.assertNotIn("secret-server-detail", out + err)

    def test_apply_reports_counts(self):
        api = FakeApi()
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, _ = self.run_main("--folder", folder, "--apply", environ={"LABELBOX_API_KEY": "key"},
                                         api_factory=lambda _key: api)
        self.assertEqual(code, 0)
        self.assertIn("uploaded now: 3", out)
        self.assertIn("prelabels: imported", out)

    def test_apply_reports_rows_uploaded_again(self):
        api = FakeApi(existing={COLOR}, unprocessed={COLOR})
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, _ = self.run_main("--folder", folder, "--apply", environ={"LABELBOX_API_KEY": "key"},
                                         api_factory=lambda _key: api)
        self.assertEqual(code, 0)
        self.assertIn("uploaded now: 3", out)
        self.assertIn("of which 1 again: Labelbox had not processed their videos", out)

    def test_delete_lists_first_and_deletes_only_with_apply(self):
        cleanup = CleanupTests("test_listing_counts_only_this_folders_work_and_deletes_nothing")
        cleanup.setUp()
        with tempfile.TemporaryDirectory() as folder:
            make_folder(Path(folder))
            code, out, _ = self.run_main("--folder", folder, "--delete", environ={"LABELBOX_API_KEY": "key"},
                                         api_factory=lambda _key: sdk_api(cleanup.client))
            self.assertEqual(code, 0)
            self.assertIn("nothing was deleted", out)
            self.assertEqual(cleanup.events, [])
            code, out, _ = self.run_main("--folder", folder, "--delete", "--apply",
                                         environ={"LABELBOX_API_KEY": "key"},
                                         api_factory=lambda _key: sdk_api(cleanup.client))
        self.assertEqual(code, 0)
        self.assertIn("Deleted what this folder uploaded: 2 study batches, 1 prelabel imports, 3 data rows", out)
        self.assertEqual(len([e for e in cleanup.events if e[0] == "delete row"]), 3)


def grown_view_form():
    """The view review form as reviewers edited it in Labelbox: options added at the end and project instructions."""
    form = copy.deepcopy(view_review.build_form())
    options = form["classifications"][0]["options"]
    options += [{**options[0], "value": value, "label": f"{value}: added in Labelbox"}
                for value in ("A4C_RV", "PLAX_ZOOM_MV")]
    form["projectInstructions"] = "https://example.invalid/guide.pdf"
    return form


class LaterBatchTests(unittest.TestCase):
    """A second batch of the view relabelling project, uploaded next to a first that reviewers have labelled."""

    TARGET = WORKSPACES["view_relabel"][VIEW_REVIEW]

    def later_plan(self, folder, batch=2):
        root = make_view_folder(Path(folder))
        (root / ITEMS / BATCH_FILE).write_text(json.dumps({"batch": batch}), encoding="utf-8")
        return read_plan(root)

    def test_a_later_batch_has_its_own_batch_and_prelabel_names(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as later:
            one, two = read_plan(make_view_folder(Path(first))), self.later_plan(later)
        self.assertEqual((one.batch, two.batch), (None, 2))
        self.assertEqual(one.predictions_name, VIEW_RELABEL.predictions_name)  # the first batch's, unchanged.
        self.assertEqual(two.predictions_name, f"{VIEW_RELABEL.predictions_name}, batch 2")
        (name_one,), (name_two,) = one.batches(VIEW_REVIEW), two.batches(VIEW_REVIEW)
        self.assertTrue(name_one.startswith(f"{VIEW_RELABEL.batch_prefix} ") and not name_one.startswith(
            f"{VIEW_RELABEL.batch_prefix} 2 "))
        self.assertTrue(name_two.startswith(f"{VIEW_RELABEL.batch_prefix} 2 "))
        self.assertEqual(two.only(VIEW_REVIEW).batch, 2)
        self.assertEqual(preview(two, WORKSPACES["view_relabel"])["rows"][0]["batch"], name_two)

    def test_a_bad_batch_file_is_refused(self):
        for text in ('{"batch": 1}', '{"batch": "2"}', '{"batch": true}', "[2]", "not json"):
            with tempfile.TemporaryDirectory() as folder:
                root = make_view_folder(Path(folder))
                (root / ITEMS / BATCH_FILE).write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(UploadError, BATCH_FILE):
                    read_plan(root)

    def test_the_upload_imports_the_later_batchs_prefills_under_its_own_name(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.later_plan(folder)
        api = FakeApi()
        result = ensure_upload(api, plan)
        self.assertEqual(api.prelabel_name, f"{VIEW_RELABEL.predictions_name}, batch 2")
        self.assertEqual(list(api.batches[f"project-{VIEW_REVIEW}"]), list(plan.batches(VIEW_REVIEW)))
        self.assertTrue(result.prelabels_imported)

    def test_rows_only_sends_the_rows_and_neither_batches_nor_prefills(self):
        with tempfile.TemporaryDirectory() as folder:
            plan = self.later_plan(folder)
        api = FakeApi()

        result = ensure_upload(api, plan, rows_only=True)

        self.assertEqual(api.calls, [("workspace", (VIEW_REVIEW,), True), ("remove unprocessed", ()), "upload"])
        self.assertEqual((result.uploaded, result.batches, result.prelabels_imported), (2, {}, False))
        result = ensure_upload(api, plan)  # then --apply alone: nothing sent again, one batch, its prefills.
        self.assertEqual(result.uploaded, 0)
        self.assertEqual(result.created_batches, {VIEW_REVIEW: 1})
        self.assertTrue(result.prelabels_imported)

    def client(self, normalized):
        ontology = SimpleNamespace(name=self.TARGET.ontology_name, uid="live", normalized=normalized)
        project = FakeProject(self.TARGET.project_name, ontology=ontology, labels=1000)
        project.batch_list.append(SimpleNamespace(name=f"{VIEW_RELABEL.batch_prefix} first"))
        client = FakeClient(projects=[project], datasets=[fake_dataset(self.TARGET.dataset_name)],
                            ontologies=[ontology])
        api = OfflineApi(client, project_type=SimpleNamespace(name="name"), dataset_type=SimpleNamespace(name="name"),
                         media_type="video", targets=WORKSPACES["view_relabel"], sleep=lambda _seconds: None)
        return client, project, ontology, api

    def test_a_form_grown_in_labelbox_is_used_as_it_is(self):
        client, project, ontology, api = self.client(grown_view_form())

        workspace = api.ensure_workspace([VIEW_REVIEW], create=True)

        self.assertIs(workspace.ontologies[VIEW_REVIEW], ontology)
        self.assertIs(project.ontology(), ontology)
        self.assertEqual(client.created, [])
        self.assertEqual(ontology.normalized, grown_view_form())  # nothing was changed in it.

    def test_a_committed_option_changed_removed_or_archived_in_labelbox_is_refused(self):
        def changed(edit):
            form = grown_view_form()
            edit(form["classifications"][0]["options"])
            return form

        for form in (changed(lambda options: options[0].update(label="another text")),
                     changed(lambda options: options.pop(0)),
                     changed(lambda options: options[0].update(archived=True)),
                     changed(lambda options: options.insert(0, options.pop(1))),
                     {**grown_view_form(), "classifications": grown_view_form()["classifications"][:1]}):
            client, project, ontology, api = self.client(form)
            with self.assertRaisesRegex(UploadError, "differs from the committed form"):
                api.ensure_workspace([VIEW_REVIEW], create=True)
            self.assertEqual(client.created, [])

    def test_only_the_view_relabelling_form_may_grow(self):
        self.assertTrue(self.TARGET.form_may_grow)
        self.assertFalse(any(target.form_may_grow for name, workspace in WORKSPACES.items() if name != "view_relabel"
                             for target in workspace.values()))
        form = build_form()
        form["projectInstructions"] = "https://example.invalid/guide.pdf"
        client = FakeClient(ontologies=[SimpleNamespace(name=TARGETS[COLUMN_REVIEW].ontology_name, uid="old",
                                                        normalized=form)])
        with self.assertRaisesRegex(UploadError, "differs from the committed form"):
            sdk_api(client).ensure_workspace(FORMS, create=True)

    def test_the_view_relabelling_dataset_may_carry_an_added_guide_link(self):
        guide = DATASET_DESCRIPTION + " Annotation guide: https://example.invalid/guide - PDF in the project."
        client, _, _, api = self.client(grown_view_form())
        client.datasets[0] = fake_dataset(self.TARGET.dataset_name, guide)
        api.ensure_workspace([VIEW_REVIEW], create=True)
        self.assertEqual(client.created, [])
        for description in ("Someone else's. " + DATASET_DESCRIPTION, "someone else's", "", None):
            client, _, _, api = self.client(grown_view_form())
            client.datasets[0] = fake_dataset(self.TARGET.dataset_name, description)
            with self.assertRaisesRegex(UploadError, "not an unconnected pilot dataset"):
                api.ensure_workspace([VIEW_REVIEW], create=True)
        client, _, _, api = self.client(grown_view_form())
        connected = fake_dataset(self.TARGET.dataset_name, guide)
        connected.iam_integration = lambda: SimpleNamespace(name="bucket")
        client.datasets[0] = connected
        with self.assertRaisesRegex(UploadError, "not an unconnected pilot dataset"):
            api.ensure_workspace([VIEW_REVIEW], create=True)

    def test_only_the_view_relabelling_dataset_description_may_grow(self):
        self.assertTrue(self.TARGET.description_may_grow)
        self.assertFalse(any(target.description_may_grow for name, workspace in WORKSPACES.items()
                             if name != "view_relabel" for target in workspace.values()))
        grown = FakeClient(datasets=[fake_dataset(t.dataset_name, DATASET_DESCRIPTION + " Guide: x.")
                                     for t in TARGETS.values()])
        with self.assertRaisesRegex(UploadError, "not an unconnected pilot dataset"):
            sdk_api(grown).ensure_workspace(FORMS, create=True)

    def test_a_data_row_read_that_fails_is_read_again(self):
        client, _, _, api = self.client(grown_view_form())
        with tempfile.TemporaryDirectory() as folder:
            plan = self.later_plan(folder)
        workspace = api.ensure_workspace([VIEW_REVIEW], create=False)
        key = plan.rows[0].global_key
        client.rows[key] = SimpleNamespace(dataset=lambda: client.datasets[0])
        failures, read = [RuntimeError("Internal server error")] * len(LOOKUP_WAITS), client.get_data_row

        def flaky(uid):
            if failures:
                raise failures.pop()
            return read(uid)

        client.get_data_row = flaky
        self.assertEqual(api.existing_global_keys(workspace, plan.rows), {key})
        failures.extend([RuntimeError("Internal server error")] * (len(LOOKUP_WAITS) + 1))
        with self.assertRaises(StepFailed):
            api.existing_global_keys(workspace, plan.rows)

    def test_a_half_made_row_counts_as_absent_and_is_uploaded_again(self):
        class ResourceNotFoundError(Exception):  # the SDK's, as the uploader sees it: by name.
            pass

        client, _, _, api = self.client(grown_view_form())
        with tempfile.TemporaryDirectory() as folder:
            plan = self.later_plan(folder)
        workspace = api.ensure_workspace([VIEW_REVIEW], create=False)
        kept, gone = plan.rows[0].global_key, plan.rows[1].global_key
        client.rows[kept] = SimpleNamespace(dataset=lambda: client.datasets[0])
        client.rows[gone] = SimpleNamespace(dataset=lambda: None)  # no dataset: a row made half way.
        self.assertEqual(api.existing_global_keys(workspace, plan.rows), {kept})
        read = client.get_data_row
        client.get_data_row = lambda uid: (_ for _ in ()).throw(ResourceNotFoundError(uid)) if uid == gone else read(uid)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(api.existing_global_keys(workspace, plan.rows), {kept})
        self.assertIn(gone, err.getvalue())
        client.get_data_row = lambda uid: (_ for _ in ()).throw(KeyError(uid)) if uid == gone else read(uid)
        with self.assertRaises(StepFailed):  # any other failed read still stops the run.
            api.existing_global_keys(workspace, plan.rows)

    @unittest.skipUnless(importlib.util.find_spec("labelbox"), "Labelbox SDK not installed")
    def test_the_first_batchs_import_is_left_alone(self):
        created, deleted = [], []

        class Job:
            state, errors = None, []

            def wait_till_done(self):
                return None

        class PredictionImport:
            @classmethod
            def create_from_objects(cls, **kwargs):
                created.append(kwargs)
                return Job()

        first = SimpleNamespace(name=VIEW_RELABEL.predictions_name, state=None, errors=[],
                                wait_till_done=lambda: None, delete=lambda: deleted.append("first"))
        form = grown_view_form()
        for number, question in enumerate(form["classifications"]):
            question["featureSchemaId"] = f"q{number}"
            for choice, option in enumerate(question.get("options", [])):
                option["featureSchemaId"] = f"q{number}.o{choice}"
        project = SimpleNamespace(uid="project", get_mal_prediction_imports=lambda: [first],
                                  get_label_count=lambda: 1000, enable_model_assisted_labeling=lambda enabled: None)
        workspace = Workspace({}, {VIEW_REVIEW: project}, {VIEW_REVIEW: SimpleNamespace(normalized=form)})
        with tempfile.TemporaryDirectory() as folder:
            plan = self.later_plan(folder)
        with mock.patch("labelbox.schema.annotation_import.MALPredictionImport", PredictionImport):
            self.assertTrue(sdk_api(None).ensure_prelabels(workspace, plan.prelabel_items(), name=plan.predictions_name,
                                                           refresh=True, form=VIEW_REVIEW))
        self.assertEqual(deleted, [])
        self.assertEqual(created[0]["name"], f"{VIEW_RELABEL.predictions_name}, batch 2")
        self.assertEqual([p["dataRow"]["globalKey"] for p in created[0]["predictions"]], [VIEW_KEY_PREFIX + "a" * 24])

    def test_main_rows_only_goes_with_an_upload_and_says_what_is_left(self):
        with tempfile.TemporaryDirectory() as folder:
            self.later_plan(folder)
            for action in ([], ["--delete", "--apply"]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    main(["--folder", folder, "--rows-only", *action], environ={})
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["--folder", folder, "--apply", "--rows-only"], environ={"LABELBOX_API_KEY": "key"},
                            api_factory=lambda _key: FakeApi())
        self.assertEqual(code, 0)
        self.assertIn("uploaded now: 2", out.getvalue())
        self.assertIn("no batch and no prelabel yet", out.getvalue())
        self.assertNotIn("study batches", out.getvalue())


if __name__ == "__main__":
    unittest.main()
