"""``Atlas.select`` and ``Atlas.show`` on the fixture release ``tests/data/atlas/v1.1``: the same ``Selection`` as
``Results.select`` and the same page as ``Results.show`` (pocketvina.workspace), with the fields only an Atlas page
has (protein information, pocket pLDDT, identifier rows, stored PoseBusters results). The page is also built over
HTTP (the ``atlas_server`` fixture of conftest); the page itself is checked in a headless browser outside the suite.

Only fixture identifiers are written here (UniProt accessions and PVL IDs); everything else comes from the data at
run time. Expected poses come from ``posefile.Reader`` on the fixture's pose files.
"""
import gzip
import hashlib
import html
import io
import json
import logging
import os
import re
import shutil
import sys
import types
import urllib.parse
from pathlib import Path

import pytest
from rdkit import Chem

from pocketvina import pdbqt, workspace
from pocketvina.atlas import (
    CHEMBL_COLUMNS,
    CHEMBL_URL,
    MAX_LIGANDS,
    NON_DRUG,
    TOP_HITS,
    Atlas,
    _across,
    _chembl_cells,
    _fixed,
    _pb,
    _ranks,
    _with_salt_forms,
)
from pocketvina.io import posefile, sas
from pocketvina.selection import Selection, pose_name

ABL1 = "P00519"
EGFR = "P00533"
PTGS2 = "P35354"
PAIR = (ABL1, "PVL00129")     # pf 0, stored PoseBusters result
REDOCK = (ABL1, "PVL02203")   # pf 1 (poses_redock), no stored PoseBusters result
NO_TOP = (EGFR, "PVL02131")   # no stored top pose (top_len 0)
OTHER = (ABL1, "PVL00958")    # an entry not docked as the drug; the last row of ABL1
NO_ROW = (PTGS2, "PVL00257")  # no row of this pair


@pytest.fixture(scope="module")
def atlas(atlas_dir) -> Atlas:
    return Atlas(atlas_dir)


def stored(atlas, atlas_dir, protein, ligand):
    """(row, {pocket: engine output bytes}, top pose bytes or None) of a pair, read with posefile.Reader."""
    pair = atlas._pair(protein, ligand)
    with posefile.Reader(atlas_dir / pair.ref["file"]) as reader:
        blocks = {k: reader.modes(pair.index, k) for k in range(1, reader.K + 1)}
        top = reader.top(pair.index)
    return pair.row, {k: b for k, b in blocks.items() if b}, top


def payload(path):
    return workspace.page_payload(Path(path).read_text(encoding="utf-8"))


def top_hits(atlas, protein):
    """(the protein's rows best first, its rows of drugs, its Top hits): as the Atlas site's protein page lists them,
    the drugs whose highest-affinity pose is PoseBusters-valid (pb 0)."""
    raw = atlas._protein_json(protein)
    rows = [dict(zip(raw["columns"], r, strict=False)) for r in raw["rows"]]
    drugs = [r for r in rows if not r["flags"] & NON_DRUG]
    return rows, drugs, [r for r in drugs if r["pb"] == 0]


# --- select --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pocket, mode", [(None, 1), (2, 1), ("all", 1), (None, 3), (None, "all"), (2, "all"),
                                          ("all", 3), ("all", "all")])
@pytest.mark.parametrize("which", [PAIR, REDOCK, NO_TOP])
def test_select_poses(atlas, atlas_dir, which, pocket, mode):
    """The poses, scores and models picked by the pocket / mode rules of Results.select, from the release's pose
    files (pf 0 and pf 1), with the pair's best pose by default."""
    row, blocks, top = stored(atlas, atlas_dir, *which)
    sel = atlas.select(*which, pocket=pocket, mode=mode)
    assert isinstance(sel, Selection) and sel.results_dir is None
    assert (sel.protein, sel.ligand, sel.ligand_idx) == (which[0], which[1], row["cidx"])
    assert (sel.best_pocket, sel.best_mode, sel.vina) == (row["pocket"], row["mode"], row["vina"])
    assert (sel.pocket, sel.mode) == (pocket, mode) and sel.docked_pockets == sorted(blocks)
    assert sel.smiles and sel.smiles_docked
    records = {k: pdbqt.parse_modes(b) for k, b in blocks.items()}
    pockets = [row["pocket"]] if pocket is None else sorted(blocks) if pocket == "all" else [pocket]
    want = []
    for k in pockets:
        if mode == "all":
            want += [(k, r.mode) for r in records[k]]
        elif mode == 1:
            want.append((k, row["mode"]) if k == row["pocket"] else (k, min(records[k], key=lambda r: (r.affinity,
                                                                                                    r.mode)).mode))
        elif mode <= len(records[k]):
            want.append((k, mode))
    assert list(zip(sel.poses["pocket"], sel.poses["mode"], strict=False)) == want
    for p in sel._poses:
        record = records[p.pocket][p.mode - 1]
        assert p.model == pdbqt.model(blocks[p.pocket], p.mode) and p.vina == pytest.approx(record.affinity)
    has_best = (row["pocket"], row["mode"]) in want
    assert sel._top_sdf == (top.decode() if top and has_best else None)


def test_select_names(atlas):
    cases = {(None, 1): "top", ("all", 1): "pocketall_top", ("all", "all"): "pocketall_modes",
             ("all", 3): "pocketall_m03", (None, "all"): f"pk{atlas._pair(*PAIR).row['pocket']}_modes",
             (2, 3): "pk2_m03"}
    for (pocket, mode), end in cases.items():
        assert atlas.select(*PAIR, pocket=pocket, mode=mode).name == f"{pose_name(*PAIR)}_{end}"
    # any identifier of the protein and of the drug: the selection is named by UniProt accession and PVL ID
    drug = atlas.drug(PAIR[1])
    assert atlas.select("ABL1", drug.catalogue_numbers[0]).name == f"PV_{ABL1}_{PAIR[1]}_top"


def test_select_errors(atlas, monkeypatch):
    for kwargs, err, match in [
            (dict(pocket=9), ValueError, rf"pocket 9 has no poses of ligand '{PAIR[1]}' in protein '{ABL1}'.*"
                                         r"pockets with poses: 1, 2, 3, 4, 5"),
            (dict(pocket=2, mode=99), ValueError, "mode 99 is out of range: pocket 2 has modes 1 to"),
            (dict(pocket="all", mode=99), ValueError, "no pocket has that many modes"),
            (dict(pocket=0), ValueError, "pocket must be a pocket number"),
            (dict(mode="best"), ValueError, "mode must be a mode number")]:
        with pytest.raises(err, match=match):
            atlas.select(*PAIR, **kwargs)
    with pytest.raises(ValueError, match=f"no result for {NO_ROW[1]}"):
        atlas.select(*NO_ROW)
    with pytest.raises(KeyError, match="no protein"):
        atlas.select("NOSUCHGENE", PAIR[1])
    with pytest.raises(KeyError, match="no drug"):
        atlas.select(ABL1, "nosuchdrug")
    # a row whose pose file record has no output in any pocket
    monkeypatch.setattr("pocketvina.atlas.pose_records", lambda source, records, map=map: [([None] * 5, None)])
    match = rf"{ABL1}/{PAIR[1]}: Atlas mode data unavailable.*Pockets with mode data: none"
    with pytest.raises(ValueError, match=match):
        atlas.select(*PAIR)


@pytest.mark.parametrize("lose_best", [True, False])
def test_select_partial_archive(atlas, atlas_dir, monkeypatch, caplog, lose_best):
    row, blocks, _ = stored(atlas, atlas_dir, *PAIR)
    best = row["pocket"]
    other = next(k for k in blocks if k != best)
    lost = best if lose_best else other
    kept = other if lose_best else best
    intact = atlas.select(*PAIR, pocket=kept, mode="all")
    remaining = [blocks.get(k) if k != lost else None for k in range(1, 6)]
    monkeypatch.setattr("pocketvina.atlas.pose_records", lambda *args: [(remaining, None)])

    with pytest.raises(ValueError, match=rf"mode data unavailable for scored pockets: {lost}"):
        atlas.select(*PAIR, pocket=lost)
    if lose_best:
        with pytest.raises(ValueError, match="mode data unavailable"):
            atlas.select(*PAIR)
    else:
        assert atlas.select(*PAIR).best_pocket == best
    assert atlas.select(*PAIR, pocket=kept, mode="all").poses.equals(intact.poses)
    selected = atlas.select(*PAIR, pocket="all", mode="all")
    assert selected.unavailable_pockets == (lost,)
    assert selected.best_pocket == best
    assert set(selected.poses.pocket) == set(blocks) - {lost}
    assert len(selected.poses) == sum(len(pdbqt.parse_modes(b)) for k, b in blocks.items() if k != lost)
    assert f"scored pockets: {lost}" in caplog.text
    assert f"unavailable for pockets {lost}" in repr(selected)
    each = atlas.select(*PAIR, pocket="all")
    initial = workspace._initial(each, ABL1, list(blocks))
    assert initial["pocket"] in each.docked_pockets
    assert initial["view"] == ("modes" if lose_best else "best")
    assert lost not in initial["show"]


def test_select_summary(atlas):
    sel = atlas.select(*PAIR, pocket="all", mode="all")
    first = repr(sel).splitlines()[0]
    assert first.startswith(f"Selection {pose_name(*PAIR)}: protein {ABL1}, ligand {PAIR[1]}, every mode in each "
                            "pocket")
    assert sel.smiles in repr(sel)
    page = sel._repr_html_()
    assert pose_name(*PAIR) in page and "pair.show(), pair.bust(), pair.export()" in page
    # the website's wording: "highest-affinity", never "best" before pose, mode, Vina, ... in what a reader sees
    for pocket in (None, sel.best_pocket, "all"):
        for mode in (1, 2, "all"):
            shown = atlas.select(*PAIR, pocket=pocket, mode=mode)
            for text in (repr(shown), shown._repr_html_()):
                assert "lowest Vina score (kcal/mol)" in text
                assert not re.search(r"best\W+(pose|mode|score|vina|pocket|drug)", text, re.IGNORECASE), text
            assert "highest-affinity pose" in shown._repr_html_()


# --- files ---------------------------------------------------------------------------------------------------------

def test_export(atlas, tmp_path, monkeypatch):
    """SDF: one record per pose with protein, ligand, pocket, mode and affinity as properties, the best pose at the
    stored top pose's coordinates; PDBQT: the models as stored, each with a REMARK."""
    monkeypatch.chdir(tmp_path)
    sel = atlas.select(*PAIR)
    path = sel.export()
    assert path == str(tmp_path / f"{pose_name(*PAIR)}_top.sdf")
    (mol,) = Chem.ForwardSDMolSupplier(io.BytesIO(Path(path).read_bytes()), removeHs=False)
    assert {k: mol.GetProp(k) for k in ("protein_id", "ligand_id", "pocket", "mode", "affinity")} == {
        "protein_id": ABL1, "ligand_id": PAIR[1], "pocket": str(sel.best_pocket), "mode": str(sel.best_mode),
        "affinity": str(sel.vina)}
    top = Chem.RemoveHs(Chem.MolFromMolBlock(sel._top_sdf, removeHs=False))
    assert sorted(map(tuple, Chem.RemoveHs(mol).GetConformer().GetPositions().round(2).tolist())) == \
        sorted(map(tuple, top.GetConformer().GetPositions().round(2).tolist()))
    every = atlas.select(*PAIR, pocket="all")
    path = every.export(tmp_path / "x.pdbqt", fmt="pdbqt")
    data = Path(path).read_bytes()
    models = pdbqt.parse_modes(data)
    assert len(models) == len(every._poses) == 5
    lines = data.decode().splitlines()
    assert [line for line in lines if line.startswith("REMARK POCKETVINA")] == [
        f"REMARK POCKETVINA protein {ABL1} ligand {PAIR[1]} pocket {p.pocket} mode {p.mode}" for p in every._poses]


def test_export_protein_is_the_alphafold_model(atlas, atlas_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sel = atlas.select(*REDOCK)
    path = sel.export_protein()
    assert path == str(tmp_path / f"PV_{ABL1}.pdb")
    af = atlas._protein_json(ABL1)["af_id"]
    model = gzip.decompress((atlas_dir / "structures" / f"{af}.pdb.gz").read_bytes()).decode()
    assert Path(path).read_text() == model and model.count("\nATOM") > 100


def test_export_with_the_protein(atlas, atlas_dir, tmp_path, monkeypatch):
    """export(protein=True) of an Atlas pair: the poses and the AlphaFold model, next to each other, as [poses,
    protein]; export(ligand=False, protein=True): the model only, as export_protein() writes it."""
    sel = atlas.select(*PAIR, pocket="all")
    af = atlas._protein_json(ABL1)["af_id"]
    model = gzip.decompress((atlas_dir / "structures" / f"{af}.pdb.gz").read_bytes()).decode()
    poses = Path(sel.export(tmp_path / "expected.sdf")).read_bytes()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    paths = sel.export(protein=True)
    assert paths == [str(work / f"{pose_name(*PAIR)}_pocketall_top.sdf"), str(work / f"PV_{ABL1}.pdb")]
    assert Path(paths[0]).read_bytes() == poses and Path(paths[1]).read_text() == model
    sub = work / "sub"
    sub.mkdir()
    assert sel.export(sub, fmt="pdbqt", protein=True) == [str(sub / f"{pose_name(*PAIR)}_pocketall_top.pdbqt"),
                                                          str(sub / f"PV_{ABL1}.pdb")]
    path = sel.export(tmp_path / "only" / "protein.pdb", ligand=False, protein=True)
    assert path == str(tmp_path / "only" / "protein.pdb") and os.listdir(tmp_path / "only") == ["protein.pdb"]
    assert Path(path).read_text() == model


def test_export_paths(atlas, tmp_path, monkeypatch):
    """As for a pair of results: a path without an extension is a folder, made if needed; a file whose extension is
    not its format's (.sdf or .pdbqt for the poses, .pdb for the protein) is an error before anything is written or
    the AlphaFold model read."""
    sel = atlas.select(*PAIR)
    monkeypatch.chdir(tmp_path)
    poses = f"{pose_name(*PAIR)}_top"
    assert sel.export("poses", protein=True) == [str(tmp_path / "poses" / f"{poses}.sdf"),
                                                 str(tmp_path / "poses" / f"PV_{ABL1}.pdb")]
    assert sel.export("modes", fmt="pdbqt") == str(tmp_path / "modes" / f"{poses}.pdbqt")
    assert sel.export_protein("protein") == str(tmp_path / "protein" / f"PV_{ABL1}.pdb")
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert written == ["modes", f"modes/{poses}.pdbqt", "poses", f"poses/PV_{ABL1}.pdb", f"poses/{poses}.sdf",
                       "protein", f"protein/PV_{ABL1}.pdb"]
    monkeypatch.setattr(sel._source, "protein_pdb", lambda protein: pytest.fail("the protein was read"))
    with pytest.raises(ValueError, match=re.escape(f"{tmp_path / 'abl1.pdb'}: poses are written as SDF; use a .sdf "
                                                   "name, or fmt='pdbqt' for .pdbqt")):
        sel.export("abl1.pdb", protein=True)
    with pytest.raises(ValueError, match=re.escape(f"{tmp_path / 'x.sdf'}: the protein is written as PDB; use a .pdb "
                                                   "name")):
        sel.export_protein("x.sdf")
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == written


def test_bust_one_pose(atlas):
    """PoseBusters on the stored top pose against the AlphaFold model: the same verdict as the release's."""
    pytest.importorskip("posebusters")
    sel = atlas.select(*PAIR)
    df = sel.bust(workers=1)
    assert df[["pocket", "mode"]].values.tolist() == [[sel.best_pocket, sel.best_mode]]
    row = atlas._pair(*PAIR).row
    assert df["pb_status"].iloc[0] == atlas.meta["pb_status"][row["pb"]] == "valid"


# --- the page ------------------------------------------------------------------------------------------------------

def test_show_page_data(atlas, atlas_dir, tmp_path, monkeypatch, capsys):
    """atlas.show: the page of format 1 that Results.show writes (PV_<UniProt>.html), with the protein's AlphaFold
    model, its Top hits as the Atlas site lists them (the drugs with a PoseBusters-valid pose, best first, ranked among
    the protein's drugs) with their poses in every pocket and their top pose, and the Atlas fields: the protein's
    information, the pockets' pLDDT, the identifier rows, the stored PoseBusters result and the Top hits text."""
    monkeypatch.chdir(tmp_path)
    path = atlas.show("ABL1")
    assert path == str(tmp_path / f"PV_{ABL1}.html") and "open it in a web browser" in capsys.readouterr().out
    data = payload(path)
    assert data["format"] == 1 and data["maxLigands"] == MAX_LIGANDS == 25
    (prot,) = data["proteins"]
    raw = atlas._protein_json(ABL1)
    rows, drugs, hits = top_hits(atlas, ABL1)
    assert 0 < len(hits) < len(drugs) < len(rows)  # the fixture has rows of both kinds that Top hits leave out
    assert (prot["id"], prot["name"], prot["key"]) == (ABL1, ABL1, f"structures/{raw['af_id']}.pdb")
    assert prot["pdb"] == atlas._structure(raw) and prot["n"] == len(drugs) and prot["topNote"] == TOP_HITS
    assert [item["lig"] for item in prot["rows"]] == [row["cidx"] for row in hits]
    assert prot["docked"] == [1, 2, 3, 4, 5]
    assert [p["plddt"] for p in prot["pockets"]] == [round(p["plddt"], 1) for p in raw["pockets"]]
    points = sas.decode((atlas_dir / "sas" / f"{ABL1}.json.gz").read_bytes())  # P2Rank's SAS points, without the id
    assert prot["sas"] == {k: points[k] for k in ("pockets", "other_pockets", "rest")} and prot["sas"]["pockets"]
    assert prot["topColumns"] == [{"label": label, "tip": tip} for label, tip in CHEMBL_COLUMNS]  # the ChEMBL columns
    assert all(len(item["topValues"]) == 2 for item in prot["rows"])
    assert data["initial"] == {"protein": ABL1, "ligand": None, "view": "best", "pocket": None, "mode": None,
                               "allModes": False, "show": [1, 2, 3, 4, 5], "userShow": False, "tab": "top"}
    checks = atlas.meta["pb_checks"]
    for item, row in zip(prot["rows"], hits, strict=False):
        _, blocks, top = stored(atlas, atlas_dir, ABL1, row["pvl"])
        assert (item["lig"], item["rank"], item["vina"], item["pocket"], item["mode"]) == (
            row["cidx"], drugs.index(row) + 1, row["vina"], row["pocket"], row["mode"])
        assert item["sdf"] == (top.decode() if top else None)
        assert [k["rank"] for k in item["pockets"]] == sorted(blocks)
        for k in item["pockets"]:
            assert k["pdbqt"].encode() == blocks[k["rank"]]
            assert len(k["modes"]) == len(pdbqt.parse_modes(blocks[k["rank"]]))
        assert item["pb"] == {"status": "valid", "valid": True, "passed": len(checks), "total": len(checks),
                              "failed": []}
        ligand = data["ligands"][str(row["cidx"])]
        drug = atlas._drug_info(row["pvl"], row["cat"])
        assert ligand["id"] == (drug.name or row["pvl"]) and ligand["name"] == row["pvl"]
        assert ligand["svg"].startswith("<svg")
        ids = ligand["ids"]
        assert ids[0]["label"] == "Name" and ids[1] == {"label": "PVL ID", "value": row["pvl"], "tip": ids[1]["tip"]}
        assert all(isinstance(x["value"], str) and x["value"] for x in ids)
        assert [x["label"] for x in ids][1:] == [label[:1].upper() + label[1:] for label, _ in drug._rows()]
        assert all(x["href"].startswith("https://") for x in ids if "href" in x)
        assert "Docked as" not in [x["label"] for x in ids]
    pair_row = next(row for row in hits if row["pvl"] == PAIR[1])
    chembl = next(x for x in data["ligands"][str(pair_row["cidx"])]["ids"] if x["label"] == "ChEMBL ID")
    assert chembl["href"] == f"https://www.ebi.ac.uk/chembl/explore/compound/{chembl['value']}"
    info = prot["info"]
    assert info["title"] == raw["gene"] and info["name"] == raw["protein_name"]
    assert [(x["label"], x["href"]) for x in info["links"]] == [
        ("UniProt", f"https://www.uniprot.org/uniprotkb/{ABL1}"), ("AlphaFold", f"https://alphafold.ebi.ac.uk/entry/{ABL1}")]
    assert [x["label"] for x in info["facts"]] == ["ChEMBL class", "Model"]
    assert "mean pLDDT" in info["facts"][1]["value"]
    diseases = info["diseases"]
    assert len(diseases["items"]) == len(raw["open_targets"]["diseases"]) > 0
    ensembl = raw["open_targets"]["ensembl_id"]
    assert all(d["href"].startswith(f"https://platform.opentargets.org/evidence/{ensembl}/") for d in diseases["items"])
    assert diseases["all"]["href"] == f"https://platform.opentargets.org/target/{ensembl}/associations"


ACTIVITIES = "https://www.ebi.ac.uk/chembl/explore/activities/QUERYSTRING:"
NO_RECORD = {"text": "–", "tip": "No ChEMBL record of this drug (or its salt forms) on this protein", "mut": True}
SALT_FORMS = " (mechanisms also from its salt forms)"  # in the "ChEMBL Strict" text where strict.json.gz has "moa"


def chembl_file(atlas_dir, rel):
    return json.loads(gzip.decompress((atlas_dir / "chembl_any" / rel).read_bytes()))


def query(href):
    """The query of a link to ChEMBL's activity records."""
    assert href.startswith(ACTIVITIES)
    return urllib.parse.unquote(href[len(ACTIVITIES):])


def row_of(page, cidx):
    return next(r for r in page["proteins"][0]["rows"] if r["lig"] == cidx)


def with_strict(atlas_dir, folder, change):
    """A copy of the fixture whose chembl_any/strict.json.gz is ``change(its data)``, listed in
    chembl_any/MANIFEST.json."""
    release = Path(shutil.copytree(atlas_dir, folder))
    raw = gzip.compress(json.dumps(change(chembl_file(atlas_dir, "strict.json.gz"))).encode(), mtime=0)
    (release / "chembl_any" / "strict.json.gz").write_bytes(raw)
    listing = release / "chembl_any" / "MANIFEST.json"
    listing.write_text(json.dumps(dict(json.loads(listing.read_text()), **{
        "strict.json.gz": [hashlib.sha256(raw).hexdigest(), len(raw)]})))
    return release


def test_show_chembl_values(atlas, atlas_dir):
    """Each row of Top hits has the Atlas site's two ChEMBL values: "ChEMBL Strict" from the row's flags (1 MoA,
    2 assay, 4 weak, else "–"; MoA also where chembl_any/strict.json.gz "moa" lists the protein for the row's
    catalogue number), "ChEMBL Complete" from the protein's records (chembl_any/proteins/<U>.json.gz: MoA with a
    mechanism, else "assay n · p", "–" without a record), each with a tooltip and a link to ChEMBL."""
    n = 0
    moa = chembl_file(atlas_dir, "strict.json.gz")["moa"]
    for protein in (ABL1, EGFR, PTGS2):
        records = chembl_file(atlas_dir, f"proteins/{protein}.json.gz")
        rows = {row["cidx"]: row for row in top_hits(atlas, protein)[0]}
        for item in atlas._page(protein, None)["proteins"][0]["rows"]:
            row, (first, every) = rows[item["lig"]], item["topValues"]
            flags = row["flags"] | (1 if protein in moa.get(row["cat"], []) else 0)
            rec = records["d"].get(row["pvl"])
            assert first["text"] == ("MoA" if flags & 1 else "assay" if flags & 2 else "weak" if flags & 4 else "–")
            if rec is None:
                assert every == NO_RECORD
            elif rec["m"]:
                assert (every["text"], every["href"], every["strong"]) == ("MoA", CHEMBL_URL.format(rec["mc"]), True)
                assert every["tip"].startswith("ChEMBL mechanism of action: ")
                assert every["tip"].endswith(" (opens ChEMBL)")
            else:
                best = f" · {_fixed(rec['p'])}" if rec["p"] is not None else ""
                assert (every["text"], every["sub"]) == ("assay", f"{rec['a']}{best}")
                assert query(every["href"]) == (f"parent_molecule_chembl_id:({' OR '.join(rec['par'])}) AND "
                                                f"target_chembl_id:({' OR '.join(dict.fromkeys(rec['tc']))})")
            for cell in (first, every):
                assert set(cell) <= {"text", "sub", "tip", "href", "strong", "mut"} and cell["tip"]
                assert cell.get("href", "https://www.ebi.ac.uk/chembl/explore/").startswith(
                    "https://www.ebi.ac.uk/chembl/explore/")
            n += 1
    assert n > 10
    # the documentation's drug: a mechanism of action on ABL1 (both values open the compound that carries it), strict
    # assay evidence on EGFR (the activity records of the exact structure's parent on EGFR's ChEMBL targets)
    on_abl1 = row_of(atlas._page(ABL1, None), atlas._pair(*PAIR).row["cidx"])
    mc = chembl_file(atlas_dir, f"proteins/{ABL1}.json.gz")["d"][PAIR[1]]["mc"]
    assert [(c["text"], c["href"]) for c in on_abl1["topValues"]] == [("MoA", CHEMBL_URL.format(mc))] * 2
    egfr = chembl_file(atlas_dir, f"proteins/{EGFR}.json.gz")
    rec = egfr["d"][PAIR[1]]
    first = row_of(atlas._page(EGFR, None), atlas._pair(EGFR, PAIR[1]).row["cidx"])["topValues"][0]
    assert first["text"] == "assay" and "strong" not in first and "mut" not in first
    assert first["tip"] == "ChEMBL strict binding-assay evidence (opens the activity records in ChEMBL)"
    assert query(first["href"]) == (f"parent_molecule_chembl_id:({' OR '.join(rec['xp'])}) AND "
                                    f"target_chembl_id:({' OR '.join(dict.fromkeys([egfr['tc'], *rec['tc']]))})")


def test_show_chembl_values_without_chembl_any(atlas, atlas_dir, tmp_path):
    """A release or download without chembl_any/ (release/v1.1, a download of PocketVina 0.4.2): "ChEMBL Strict" only,
    as the site shows it without the records (a value links to the drug's ChEMBL ID; the release's flags, so its text
    does not name the salt forms); "ChEMBL Complete" is left out, not shown empty. A protein chembl_any/MANIFEST.json
    does not list: every "ChEMBL Complete" value is "–"."""
    without = Atlas(shutil.copytree(atlas_dir, tmp_path / "without", ignore=shutil.ignore_patterns("chembl_any")))
    rows = {row["cidx"]: row for row in top_hits(atlas, ABL1)[0]}
    (prot,) = without._page(ABL1, None)["proteins"]
    assert prot["topColumns"] == [{"label": "ChEMBL Strict", "tip": CHEMBL_COLUMNS[0][1].replace(SALT_FORMS, "")}]
    full = atlas._page(ABL1, None)
    for item in prot["rows"]:
        (cell,) = item["topValues"]
        row, before = rows[item["lig"]], row_of(full, item["lig"])["topValues"][0]
        assert (cell["text"], cell["tip"]) == (before["text"], before["tip"])
        if cell["text"] != "–":
            assert cell["href"] == CHEMBL_URL.format(atlas._drug_info(row["pvl"], row["cat"]).chembl_id)
    assert any(item["topValues"][0]["text"] == "MoA" for item in prot["rows"])
    release = Path(shutil.copytree(atlas_dir, tmp_path / "v1.1"))
    listing = json.loads((release / "chembl_any" / "MANIFEST.json").read_text())
    del listing[f"proteins/{ABL1}.json.gz"]
    (release / "chembl_any" / "MANIFEST.json").write_text(json.dumps(listing))
    prot = Atlas(release)._page(ABL1, None)["proteins"][0]
    assert [c["label"] for c in prot["topColumns"]] == ["ChEMBL Strict", "ChEMBL Complete"]
    assert all(item["topValues"][1] == NO_RECORD for item in prot["rows"])


def test_show_chembl_strict_counts_salt_forms(atlas, atlas_dir, tmp_path, caplog):
    """"ChEMBL Strict" is MoA also where ChEMBL records the mechanism on a salt or alternative form of the drug, as on
    the site since its round 15h: chembl_any/strict.json.gz "moa" ({catalogue number: [UniProt]}) sets the MoA bit of
    the row's flags for that protein, in Top hits and in the pair's own row. A pair the release marks MoA stays as it
    is. Without "moa" (a download made before the site added it) the values are the release's flags and the column's
    text does not name the salt forms, with no warning; a "moa" that is not as the release writes it gives a warning
    and the release's flags."""
    strict = chembl_file(atlas_dir, "strict.json.gz")
    assert SALT_FORMS in CHEMBL_COLUMNS[0][1] and strict["moa"]
    marked = [row for row in top_hits(atlas, ABL1)[0] if ABL1 in strict["moa"].get(row["cat"], [])]
    assert marked and all(row["flags"] & 1 for row in marked)  # the fixture's "moa": pairs the release marks MoA
    older = with_strict(atlas_dir, tmp_path / "without", lambda d: {k: v for k, v in d.items() if k != "moa"})
    strict_text = CHEMBL_COLUMNS[0][1].replace(SALT_FORMS, "")  # its text without "moa"
    with caplog.at_level(logging.WARNING, logger="pocketvina.atlas"):
        for protein in (ABL1, EGFR):
            page, before = atlas._page(protein, None)["proteins"][0], Atlas(older)._page(protein, None)["proteins"][0]
            assert [r["topValues"] for r in page["rows"]] == [r["topValues"] for r in before["rows"]]
            assert page["topColumns"] == [{"label": label, "tip": tip} for label, tip in CHEMBL_COLUMNS]
            assert before["topColumns"] == [{"label": "ChEMBL Strict", "tip": strict_text}, page["topColumns"][1]]
        assert not caplog.text
    # an "assay" pair of the release, and the run of a salt form (salt_forms/), made MoA by "moa"
    pair = atlas._pair(EGFR, PAIR[1])
    salt = json.loads(gzip.decompress((atlas_dir / "salt_forms" / f"{EGFR}.json.gz").read_bytes()))
    salt_cat = salt["rows"][0][salt["columns"].index("cat")]
    assert not pair.row["flags"] & 1 and salt_cat != pair.row["cat"]
    made = Atlas(with_strict(atlas_dir, tmp_path / "made", lambda d: dict(d, moa=dict(d["moa"], **{
        pair.row["cat"]: [ABL1, EGFR], salt_cat: [EGFR]}))))
    page, before = made._page(EGFR, None)["proteins"][0], atlas._page(EGFR, None)["proteins"][0]
    rec = chembl_file(atlas_dir, f"proteins/{EGFR}.json.gz")["d"][PAIR[1]]
    moa_card = CHEMBL_URL.format(rec.get("mc") or rec["xp"][0])  # the record's mechanism, else the parent
    for item, was in zip(page["rows"], before["rows"], strict=False):
        if item["lig"] == pair.row["cidx"]:
            first = item["topValues"][0]
            assert (first["text"], first["href"], first["strong"]) == ("MoA", moa_card, True) and "mut" not in first
            assert first["tip"].startswith("ChEMBL mechanism of action: a known target of this drug")
            assert first["tip"].endswith(" (opens ChEMBL)")
            assert item["topValues"][1] == was["topValues"][1]  # "ChEMBL Complete" as it was
        else:
            assert item == was
    assert page["topColumns"] == before["topColumns"]
    entry = made._pair(EGFR, salt_cat)
    assert entry.row["cat"] == salt_cat and entry.row["cidx"] != pair.row["cidx"]
    for which in (pair, entry):  # the pair's own row, after Top hits
        last = made._page(EGFR, 1, which)["proteins"][0]["rows"][-1]
        assert last["lig"] == which.row["cidx"] and last["topValues"][0]["text"] == "MoA"
    # a "moa" that is not as the release writes it: a warning, and the release's flags
    for k, moa in enumerate([[pair.row["cat"]], {pair.row["cat"]: EGFR}, {pair.row["cat"]: [1]}, "x", 0]):
        bad = Atlas(with_strict(atlas_dir, tmp_path / f"bad{k}", lambda d, moa=moa: dict(d, moa=moa)))
        with caplog.at_level(logging.WARNING, logger="pocketvina.atlas"):
            page = bad._page(EGFR, None)["proteins"][0]
        assert 'the "ChEMBL Strict" values of the page have fewer links and leave out mechanisms' in caplog.text, k
        assert [r["topValues"][0]["text"] for r in page["rows"]] == [r["topValues"][0]["text"] for r in before["rows"]]
        assert page["topColumns"][0]["tip"] == strict_text
        caplog.clear()


def test_chembl_values_follow_the_sites_rules():
    """The two values of a row as the site's components/cells.tsx draws them (with what ProteinWorkspace.tsx gives
    them, and lib/client.ts the rows), on made-up records."""
    nothing, card = {"pvl": {}, "xo": {}}, CHEMBL_URL.format
    row = {"pvl": "PVL1", "flags": 16}
    assert _chembl_cells(row, "CHEMBL5", None, nothing) == [  # no chembl_any/: "ChEMBL Strict" only
        {"text": "–", "tip": "No ChEMBL evidence (not the same as no binding)", "mut": True}]
    # MoA before assay before weak; without records the links are the drug's ChEMBL ID
    assert _chembl_cells(dict(row, flags=7), "CHEMBL5", None, nothing) == [{
        "text": "MoA", "tip": "ChEMBL mechanism of action: a known target of this drug (opens ChEMBL)",
        "href": card("CHEMBL5"), "strong": True}]
    assert _chembl_cells(dict(row, flags=6), "CHEMBL5", None, nothing) == [{
        "text": "assay", "tip": "ChEMBL strict binding-assay evidence (opens the activity records in ChEMBL)",
        "href": card("CHEMBL5")}]
    assert _chembl_cells(dict(row, flags=4), "CHEMBL5", None, nothing) == [{
        "text": "weak", "tip": "ChEMBL permissive assay evidence only (opens the activity records in ChEMBL)",
        "href": card("CHEMBL5"), "mut": True}]
    for no_id in (None, "", "chembl5", "CHEMBL5\n", "CHEMBL٥", "CHEMBL5 OR x", "javascript:x"):
        # only ChEMBL IDs are linked; without a link the tooltip does not say "(opens ...)" (the site's round 15h)
        assert _chembl_cells(dict(row, flags=1), no_id, None, nothing) == [{
            "text": "MoA", "tip": "ChEMBL mechanism of action: a known target of this drug", "strong": True}]
    assert _chembl_cells(dict(row, flags=2), None, None, nothing) == [
        {"text": "assay", "tip": "ChEMBL strict binding-assay evidence"}]
    assert _chembl_cells(dict(row, flags=4), None, None, nothing) == [
        {"text": "weak", "tip": "ChEMBL permissive assay evidence only", "mut": True}]
    # the protein's records: activity links of the parents (xp: the exact structure's) on its ChEMBL targets
    rec = {"m": 0, "a": 12, "p": 6.25, "par": ["CHEMBL7", "CHEMBL8"], "xp": ["CHEMBL7"],
           "tc": ["CHEMBL102", "CHEMBL100"], "mc": "", "mt": []}
    records = {"uniprot": "P1", "tc": "CHEMBL100", "tca": ["CHEMBL100", "CHEMBL101"], "xr": ["PVL1"],
               "d": {"PVL1": rec}}
    first, every = _chembl_cells(dict(row, flags=2), "CHEMBL5", records, nothing)
    assert first["href"] == (ACTIVITIES + "parent_molecule_chembl_id%3A(CHEMBL7)%20AND%20target_chembl_id%3A("
                             "CHEMBL100%20OR%20CHEMBL102)")
    assert every == {
        "text": "assay", "sub": "12 · 6.3",
        "tip": "12 activity records, best pChEMBL 6.3 on this protein in ChEMBL (opens them in ChEMBL)",
        "href": ACTIVITIES + "parent_molecule_chembl_id%3A(CHEMBL7%20OR%20CHEMBL8)%20AND%20target_chembl_id%3A("
                             "CHEMBL102%20OR%20CHEMBL100)"}
    for a, p, sub, tip in ((1, None, "1", "1 activity record on"),
                           (3, 9, "3 · 9.0", "3 activity records, best pChEMBL 9.0 on")):
        every = _chembl_cells(row, None, dict(records, d={"PVL1": dict(rec, a=a, p=p)}), nothing)[1]
        assert every["sub"] == sub and every["tip"].startswith(tip)
    # no record of the pair: "–", and the strict links take strict.json's parents and all the protein's targets (tca);
    # the exact structure is another drug in ChEMBL: the tooltip says so
    strict = {"pvl": {"PVL2": ["CHEMBL9"]}, "xo": {"PVL2": "Other DRUG"}}
    first, every = _chembl_cells({"pvl": "PVL2", "flags": 2}, "CHEMBL5", dict(records, xr=["PVL2"]), strict)
    assert every == NO_RECORD
    assert query(first["href"]) == "parent_molecule_chembl_id:(CHEMBL9) AND target_chembl_id:(CHEMBL100 OR CHEMBL101)"
    exact = (". From the catalogue's exact structure, which ChEMBL records as other drug (the racemate or another "
             "stereoisomer)")
    assert first["tip"] == f"ChEMBL strict binding-assay evidence{exact} (opens the activity records in ChEMBL)"
    # ChEMBL has no record of the exact structure on the protein (not in xr; also an empty xr): the value, no link
    nowhere = ". ChEMBL 37 has no record of this compound on this protein, so there is nothing to open"
    for xr in (["PVL1"], []):
        first = _chembl_cells({"pvl": "PVL2", "flags": 1}, "CHEMBL5", dict(records, xr=xr), strict)[0]
        assert first == {"text": "MoA", "strong": True,
                         "tip": f"ChEMBL mechanism of action: a known target of this drug{exact}{nowhere}"}
    assert "href" in _chembl_cells({"pvl": "PVL2", "flags": 1}, "CHEMBL5", {"d": {}}, strict)[0]  # xr not known
    # a mechanism of action in "ChEMBL Complete": on a protein complex or family; the record that carries it
    moa = dict(rec, m=2, a=1, p=None, mc="CHEMBL70", mt=["Mech A", "Mech B"], mn="SALT FORM",
               mk=["PROTEIN COMPLEX", "OTHER TYPE"], xp=[])
    first, every = _chembl_cells(dict(row, flags=1), "CHEMBL5", {"tc": None, "d": {"PVL1": moa}}, nothing)
    kind = ". Recorded on a protein complex / other type target that includes this protein, not on this protein alone"
    assert every == {"text": "MoA", "tip": f"ChEMBL mechanism of action: Mech A; Mech B (ChEMBL record salt form)"
                     f"{kind}. 1 activity record (opens ChEMBL)", "href": card("CHEMBL70"), "strong": True}
    assert first == {"text": "MoA", "tip": f"ChEMBL mechanism of action: a known target of this drug{kind} "
                     "(opens ChEMBL)", "href": card("CHEMBL70"), "strong": True}
    for m in (2, 10 ** 19):  # mechanisms without names (no list of m names is made)
        every = _chembl_cells(row, None, {"d": {"PVL1": dict(moa, m=m, mt=[], mn="", mk=[], mc="")}}, nothing)[1]
        assert every == {"text": "MoA", "tip": "ChEMBL mechanism of action: . 1 activity record (opens ChEMBL)",
                         "href": card("CHEMBL7"), "strong": True}
    # the mechanisms on salt forms (strict.json "moa"): the MoA bit of the row's flags for the proteins it lists, as
    # the site's lib/client.ts getData sets it; the row given is not changed
    salt = dict(nothing, moa={"CAT1": ["P1", "P2"]})
    row = {"pvl": "PVL1", "cat": "CAT1", "flags": 2}
    assert _with_salt_forms(row, "P1", salt) == dict(row, flags=3) and row["flags"] == 2
    assert _with_salt_forms(dict(row, flags=None), "P2", salt)["flags"] == 1
    assert _with_salt_forms(dict(row, flags=1), "P2", salt)["flags"] == 1
    for other, links in (("P3", salt), ("P1", nothing), ("P1", dict(nothing, moa={}))):
        assert _with_salt_forms(row, other, links) is row
    assert _with_salt_forms(dict(row, cat="CAT2"), "P1", salt)["flags"] == 2
    assert _chembl_cells(_with_salt_forms(row, "P1", salt), "CHEMBL5", None, salt)[0]["text"] == "MoA"
    # pChEMBL as JavaScript's toFixed(1) writes it: a tie rounds up
    assert [_fixed(x) for x in (6.25, 6.35, 8.75, 7, 0.05, 10.0)] == ["6.3", "6.3", "8.8", "7.0", "0.1", "10.0"]


def test_show_lists_max_ligands(atlas, tmp_path):
    rows, drugs, hits = top_hits(atlas, ABL1)
    two = payload(atlas.show(ABL1, path=tmp_path / "a.html", max_ligands=2))["proteins"][0]
    assert [r["lig"] for r in two["rows"]] == [r["cidx"] for r in hits[:2]]
    assert two["topNote"] == f"{TOP_HITS} The top 2 of {len(hits)} on ABL1 (max_ligands=2)."
    every = payload(atlas.show(ABL1, path=tmp_path / "b.html", max_ligands=None))
    assert [r["lig"] for r in every["proteins"][0]["rows"]] == [r["cidx"] for r in hits]
    assert every["maxLigands"] is None and every["proteins"][0]["topNote"] == TOP_HITS
    for kwargs, match in ((dict(max_ligands=0), "max_ligands must be"), (dict(theme="x"), "theme must be"),
                          (dict(molstar="x"), "molstar must be"), (dict(height=True), "height must be")):
        with pytest.raises(ValueError, match=match):
            atlas.show(ABL1, path=tmp_path / "c.html", **kwargs)
    assert not (tmp_path / "c.html").exists()


def test_pair_show(atlas, tmp_path, monkeypatch):
    """pair.show(): the page of the pair's protein with the pair selected (the first state of Results pages), named
    after the selection; a pair that is not among Top hits (beyond max_ligands, no PoseBusters result, not a drug)
    is listed after them, with its rank among the protein's drugs (none if it is not a drug); 25 rows by default."""
    monkeypatch.chdir(tmp_path)
    rows, drugs, hits = top_hits(atlas, ABL1)
    sel = atlas.select(*REDOCK, pocket="all")
    path = sel.show()
    assert path == str(tmp_path / f"{sel.name}.html")
    data = payload(path)
    assert data["initial"] == workspace._initial(sel, ABL1, [1, 2, 3, 4, 5])
    assert data["initial"]["ligand"] == sel.ligand_idx and data["initial"]["tab"] == "pair"
    assert data["maxLigands"] == MAX_LIGANDS
    (redock,) = [r for r in data["proteins"][0]["rows"] if r["lig"] == sel.ligand_idx]
    row = next(r for r in drugs if r["pvl"] == REDOCK[1])
    assert row["pb"] is None and redock["pb"] is None  # pf 1: no stored PoseBusters result, no PoseBusters row
    assert redock == data["proteins"][0]["rows"][-1] and redock["rank"] == drugs.index(row) + 1
    other = atlas.select(*OTHER)
    data = payload(other.show(path=tmp_path / "x.html", max_ligands=2))
    listed = data["proteins"][0]["rows"]
    assert [r["lig"] for r in listed] == [r["cidx"] for r in hits[:2]] + [other.ligand_idx]
    assert listed[-1]["rank"] is None and data["initial"]["ligand"] == other.ligand_idx
    assert "Docked as" in [x["label"] for x in data["ligands"][str(other.ligand_idx)]["ids"]]


def test_pair_show_posebusters_failed(atlas, tmp_path):
    """A pair whose stored PoseBusters result is invalid: the failed checks are the bits of pb_mask that are 0, named
    by meta.json pb_checks."""
    checks = atlas.meta["pb_checks"]
    rows, drugs, hits = top_hits(atlas, ABL1)
    row = next(r for r in drugs if r["pb"] == 1 and r["pb_mask"] is not None)
    sel = atlas.select(ABL1, row["pvl"])
    pb = payload(sel.show(path=tmp_path / "x.html"))["proteins"][0]["rows"][-1]["pb"]
    failed = [name for i, name in enumerate(checks) if not int(row["pb_mask"]) >> i & 1]
    assert pb == {"status": "invalid", "valid": False, "passed": len(checks) - len(failed), "total": len(checks),
                  "failed": failed}
    assert 0 < len(failed) == row["n_failed"]


def test_pair_show_entry_run(atlas, atlas_dir, tmp_path):
    """A catalogue number's own run (salt_forms/): selected, it is listed with no rank and no "Across proteins"
    (the drug's page ranks the drug's runs), as on the site."""
    salt = atlas.source.json(f"salt_forms/{ABL1}.json")
    cat = salt["rows"][0][salt["columns"].index("cat")]
    sel = atlas.select(ABL1, cat)
    data = payload(sel.show(path=tmp_path / "x.html"))
    entry = data["proteins"][0]["rows"][-1]
    assert entry["lig"] == sel.ligand_idx == salt["rows"][0][salt["columns"].index("cidx")]
    assert entry["rank"] is None and entry["across"] is None and entry["acrossTie"] is None


def test_download_tab_python_lines(atlas, tmp_path):
    """The Python lines of an Atlas page's Download tab (workspace.js pythonLines) name the protein by its gene
    (P.info.title) and the drug as the page names it (L.id): atlas.select takes both and selects the pair shown, for
    every Top hit of each protein and for a row listed after them (not docked as a drug). A title of several genes
    ("A; B") is not taken: there the lines name the protein's id (workspace.js pyProtein)."""
    pages = [atlas._page(protein, None) for protein in (ABL1, EGFR, PTGS2)]
    pages.append(payload(atlas.select(*OTHER).show(path=tmp_path / "other.html", max_ligands=1)))
    n = 0
    for data in pages:
        (prot,) = data["proteins"]
        assert prot["info"]["title"] != prot["id"]  # the gene, not the accession
        for item in prot["rows"]:
            ligand = data["ligands"][str(item["lig"])]
            assert ligand["id"] != ligand["name"]  # the drug's name, not its PVL ID
            sel = atlas.select(protein=prot["info"]["title"], ligand=ligand["id"])
            assert (sel.protein, sel.ligand_idx) == (prot["id"], item["lig"])
            n += 1
    assert n > len(pages)
    with pytest.raises(KeyError, match="no protein"):
        atlas.select(protein=f"{prot['info']['title']}; X1", ligand=ligand["id"])


def test_across_proteins():
    """The rank of the protein among the drug's best targets (compounds/<PVL>.json), as the site's pair panel says it:
    ([rank, number of docked proteins], how many proteins share the rank); outside them
    ([None, number, number of best targets], None)."""
    page = {"columns": ["uniprot", "vina"], "rows": [["P2", -9.0], ["P1", -10.0]], "n_targets": 500}
    assert _across(page, "P1") == ([1, 500], None)
    assert _across(page, "P2") == ([2, 500], 0)   # the last listed row of a cut page: no count (the test below)
    assert _across(page, "P3") == ([None, 500, 2], None)
    assert _across(dict(page, n_targets=2), "P3") == (None, None)
    assert _across(dict(page, n_targets=1), "P1") == (None, None)
    assert _across({"columns": []}, "P1") == (None, None)


def test_across_proteins_shares_the_rank_of_a_tie_block():
    """Proteins with the same Vina score share the smallest rank of their block, as the pair line, the protein page's
    own rank (_ranks) and the Atlas site do, and the next rank skips the block. How many tie follows the rank where
    the drug's page holds the whole block."""
    rows = [["P1", -10.0], ["P2", -9.0], ["P3", -9.0], ["P4", -9.0], ["P5", -8.0], ["P6", -7.0]]
    page = {"columns": ["uniprot", "vina"], "rows": rows, "n_targets": 500}
    assert _across(page, "P1") == ([1, 500], None)          # nothing shares its score
    assert all(_across(page, p) == ([2, 500], 3) for p in ("P2", "P3", "P4"))
    assert _across(page, "P5") == ([5, 500], None)          # the rank after the block of three


def test_across_proteins_leaves_out_a_count_it_cannot_know():
    """The drug's page holds only its best targets, so a tie block that reaches the last listed row may run past it:
    the rank is still the shared one the whole list gives (the block starts at or before the protein's own row), but
    how many tie is not known and the count is 0 - the page then says "tied 2nd" without a number of tied proteins.
    Where nothing is cut (n_targets == the listed rows: a drug with no more docked proteins than its page lists)
    every count is exact."""
    cols = ["uniprot", "vina"]
    full = [["P1", -10.0], ["P2", -9.0], ["P3", -9.0], ["P4", -9.0], ["P5", -9.0], ["P6", -8.0]]
    cut = {"columns": cols, "rows": full[:3], "n_targets": 500}   # the page: 3 of the drug's 500 docked proteins
    assert _across(cut, "P2") == ([2, 500], 0) and _across(cut, "P3") == ([2, 500], 0)
    assert _across(cut, "P1") == ([1, 500], None)                 # its block ends before the last listed row
    assert _across({"columns": cols, "rows": full, "n_targets": 500}, "P2") == ([2, 500], 4)   # the same rank
    assert _across({"columns": cols, "rows": full[:3], "n_targets": 3}, "P2") == ([2, 3], 2)   # nothing cut


def test_across_proteins_does_not_claim_the_last_listed_row_ties_with_no_one():
    """A block that begins at the last listed row is cut like any other: the page sees the protein alone with its
    score, but the protein after it, which the page does not hold, may share it. Such a row gets the shared rank
    without a count (0) — the page says "tied 200th" and no number — not the "#200" of a protein that ties with
    none. Where nothing is cut the page knows it really ties with none, and the count stays None."""
    cols = ["uniprot", "vina"]
    rows = [["P1", -10.0], ["P2", -9.0], ["P3", -8.0]]
    cut = {"columns": cols, "rows": rows, "n_targets": 500}       # 3 of the drug's 500 docked proteins
    assert _across(cut, "P3") == ([3, 500], 0)                    # the last listed row: the block may run past it
    assert _across(cut, "P1") == ([1, 500], None) and _across(cut, "P2") == ([2, 500], None)
    whole = {"columns": cols, "rows": rows, "n_targets": 3}       # the page holds every docked protein
    assert _across(whole, "P3") == ([3, 3], None)                 # nothing is cut: it ties with none


def test_across_proteins_without_a_score():
    """A row with no Vina score sorts after every score and shares its rank with no one: its place stays the one the
    page lists it at, and no count follows it."""
    page = {"columns": ["uniprot", "vina"], "rows": [["P1", -9.0], ["P2", None], ["P3", None]], "n_targets": 500}
    assert _across(page, "P1") == ([1, 500], None)
    assert _across(page, "P2") == ([2, 500], None) and _across(page, "P3") == ([3, 500], None)


def test_pair_show_across_proteins_tie(atlas, monkeypatch):
    """A page row carries the Across-proteins numbers of the drug's page in the keys the page of a docking run uses:
    ``across`` (the shared rank and how many proteins are docked) and ``acrossTie`` (how many share the rank, 0 where
    the drug's page cannot see the end of the block, None where nothing ties). A row not docked as its drug has
    neither: ``test_pair_show_entry_run``."""
    real = Atlas._compound_json

    def rows_of(rows):
        def compound(self, pvl, every_target=False):   # the drug's page with a tie block around the protein
            # only the two columns the Across-proteins numbers come from; the page keeps its other keys, so the
            # identifiers of the Drug tab (its entries) stay the real ones - this test looks at across/acrossTie
            return dict(real(self, pvl, every_target), columns=["uniprot", "vina"], rows=rows, n_targets=500)
        monkeypatch.setattr(Atlas, "_compound_json", compound)
        (prot,) = atlas._page(ABL1, None)["proteins"]
        return [(r["across"], r["acrossTie"]) for r in prot["rows"]]

    # the block of -9.0 reaches the last listed row: the rank is shared, the count unknown
    listed = rows_of([["X1", -10.0], [ABL1, -9.0], ["X2", -9.0]])
    assert listed and all(x == ([2, 500], 0) for x in listed)
    # one row more after the block: the page sees all of it and says how many tie
    assert ([2, 500], 2) in rows_of([["X1", -10.0], [ABL1, -9.0], ["X2", -9.0], ["X3", -8.0]])
    # the protein is the last listed row, alone with its score: a block may begin there, so again no count
    assert ([3, 500], 0) in rows_of([["X1", -10.0], ["X2", -9.0], [ABL1, -8.0]])
    # nothing ties with the protein's score
    assert ([1, 500], None) in rows_of([[ABL1, -10.0], ["X1", -9.0], ["X2", -9.0]])


def test_ranks_of_tied_scores():
    """``_ranks``: rows with the same Vina score share the smallest rank of their block, with how many share it, and
    the next rank skips the block."""
    assert _ranks([-9.4, -9.0, -9.0, -9.0, -8.1]) == [(1, 1), (2, 3), (2, 3), (2, 3), (5, 1)]
    assert _ranks([-7.0, -7.0]) == [(1, 2), (1, 2)]
    assert _ranks([-7.0]) == [(1, 1)] and _ranks([]) == []
    # the protein page's rows are sorted by score; this records (does not require) what unsorted rows would give:
    # each run keeps its order and is counted on its own
    assert _ranks([-9.0, -8.0, -9.0]) == [(1, 1), (2, 1), (3, 1)]


def test_protein_page_rank_of_tied_drugs(atlas, tmp_path):
    """The drug's rank on the protein (Top hits, Selected pair): drugs with the same Vina score get the smallest rank
    of their block and the page says how many tie; a drug nothing ties with has no tie. The fixture's ABL1 page has
    one block of two rows, whose second row is not a Top hit: selected, it gets the rank of the first."""
    _, drugs, hits = top_hits(atlas, ABL1)
    scores = [row["vina"] for row in drugs]
    assert sorted(scores.count(v) for v in set(scores)) == [1, 1, 1, 1, 1, 2]  # one tie block, of two rows
    # the smallest rank of a score is where it first appears (the page's rows are best first)
    want = {row["cidx"]: (scores.index(row["vina"]) + 1, scores.count(row["vina"]) or None) for row in drugs}
    want = {cidx: (rank, tied if tied > 1 else None) for cidx, (rank, tied) in want.items()}
    listed = atlas._page(ABL1, None)["proteins"][0]["rows"]
    assert {r["lig"]: (r["rank"], r["tie"]) for r in listed} == {h["cidx"]: want[h["cidx"]] for h in hits}
    assert any(tie for _, tie in want.values())  # the block is on the page
    second = next(row for row in drugs if row["cidx"] not in {h["cidx"] for h in hits}
                  and scores.count(row["vina"]) > 1)
    item = payload(atlas.select(ABL1, second["pvl"]).show(path=tmp_path / "tied.html"))["proteins"][0]["rows"][-1]
    assert (item["lig"], item["rank"], item["tie"]) == (second["cidx"], *want[second["cidx"]])
    assert item["rank"] < drugs.index(second) + 1  # before: the row's position, which ignored the tie


def test_show_in_a_notebook(atlas, tmp_path, monkeypatch):
    shown = []
    display = types.ModuleType("IPython.display")
    display.display = shown.append
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    monkeypatch.setattr(workspace, "in_notebook", lambda: True)
    monkeypatch.chdir(tmp_path)
    assert atlas.show(ABL1, height=640) is None and atlas.select(*PAIR).show(theme="dark") is None
    assert os.listdir(tmp_path) == [] and all(isinstance(v, workspace.NotebookView) for v in shown)
    tag = shown[1]._repr_html_()
    assert "allow-popups allow-popups-to-escape-sandbox" in tag
    page = html.unescape(re.match(r'<iframe srcdoc="([^"]*)"', tag).group(1))
    assert '<html lang="en" data-theme="dark" data-theme-setting="dark">' in page  # dark from the first paint
    assert workspace.page_payload(page)["initial"]["tab"] == "pair"


def test_show_over_http(atlas, atlas_server, tmp_path, monkeypatch):
    """The page read over HTTP (Range requests for the poses) is the page read from the folder. Ranges close together
    come in one request; a second page asks for nothing (the ranges are kept in memory, the files in the cache)."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    remote = Atlas(atlas_server.url)
    over_http = payload(remote.show(ABL1, path=tmp_path / "a.html"))
    assert over_http == payload(atlas.show(ABL1, path=tmp_path / "b.html"))
    ranges = sum(1 for _, header in atlas_server.requests if header)
    assert 0 < ranges < 3 * len(over_http["proteins"][0]["rows"])  # one each before: table B, blocks, top pose
    asked = len(atlas_server.requests)
    assert payload(remote.show(ABL1, path=tmp_path / "a2.html")) == over_http
    assert len(atlas_server.requests) == asked
    sel = remote.select(*REDOCK)
    assert payload(sel.show(path=tmp_path / "c.html"))["initial"]["ligand"] == sel.ligand_idx


def test_pb_of_a_row():
    checks, statuses = ["a", "b", "c"], ["valid", "invalid", "timeout", "missing", "error"]
    assert _pb({"pb": None, "pb_mask": None}, checks, statuses) is None
    assert _pb({"pb": 0, "pb_mask": 7}, checks, statuses) == {"status": "valid", "valid": True, "passed": 3,
                                                              "total": 3, "failed": []}
    assert _pb({"pb": 1, "pb_mask": 5.0}, checks, statuses) == {"status": "invalid", "valid": False, "passed": 2,
                                                                "total": 3, "failed": ["b"]}
    assert _pb({"pb": 2, "pb_mask": None}, checks, statuses) == {"status": "timeout", "valid": None, "passed": 0,
                                                                 "total": 0, "failed": []}


def test_results_pages_have_no_atlas_fields(real_run, tmp_path):
    """A page of docking results has none of the Atlas fields (it looks as in 0.2); links of a page may open a new tab
    (the notebook frame's sandbox), but it keeps its own origin."""
    from pocketvina.io.importer import import_legacy
    from pocketvina.io.results import Results

    with Results(import_legacy(str(real_run.root), str(tmp_path / "results"), str(real_run.smiles_csv))) as res:
        data = workspace.workspace_data(res)
    assert "info" not in data["proteins"][0] and all("plddt" not in p for p in data["proteins"][0]["pockets"])
    assert "topNote" not in data["proteins"][0] and all(r["rank"] >= 1 for r in data["proteins"][0]["rows"])
    assert "sas" not in data["proteins"][0]  # imported results have no SAS points
    assert "topColumns" not in data["proteins"][0] and all("topValues" not in r for r in data["proteins"][0]["rows"])
    assert all("ids" not in lig for lig in data["ligands"].values())
    assert {"allow-popups", "allow-popups-to-escape-sandbox"} <= set(workspace.SANDBOX.split())
    assert "allow-same-origin" not in workspace.SANDBOX


def test_page_script_draws_the_atlas_fields_only_when_present():
    js = (Path(workspace.VIEWER_DIR) / "workspace.js").read_text(encoding="utf-8")
    for part in ("D.proteins.some(p => p.info) ?", "if (L.ids) {", "P.pockets.some(p => p.plddt != null)",
                 'target="_blank" rel="noopener noreferrer"', "/^https?:\\/\\//i.test("):
        assert part in js, part
    # more columns of Top hits (P.topColumns, r.topValues; an Atlas page: the ChEMBL values): only when present, after
    # Pocket; values escaped; a link opens in a new tab and does not pick the row
    for part in ("cols = P.topColumns || [];", "cols = S.prot.topColumns || [];",
                 "cols.map(c => `<th title=\"${esc(c.tip)}\" data-top-col>${esc(c.label)}</th>`)",
                 "cols.map((_, i) => valueCell(r.topValues && r.topValues[i])).join('') + `<td class=\"r num\">",
                 '`<a class="link${cls}" href="${esc(c.href)}" target="_blank" rel="noopener noreferrer"${tip}>',
                 "esc(c.text) + (c.sub != null ? ` <span class=\"mut\">${esc(c.sub)}</span>` : '')",
                 "/^https?:\\/\\//i.test(String(c.href || ''))", 'colspan="${6 + cols.length}"',
                 "if (r && !e.target.closest('a')) choose(r, null, null, 'best');"):
        assert part in js, part
    # the site's words on an Atlas page only: "of N drugs on", "for this compound", "not among the top"
    for part in ("${P.info ? ' drugs' : ''} on", "for this ${P.info ? 'compound' : 'ligand'}",
                 "r.across[0] == null ? `not among the top ${int(r.across[2])} of ${int(r.across[1])}`"):
        assert part in js, part
