from coursework_rag.index import Hit, HybridIndex
from coursework_rag.schema import AskRequest, Evidence
from coursework_rag.tutor import Tutor


def example(id_, source, kind, topic, text, **locator):
    return Evidence(id_, "machine-learning", source, "slide", source, text, {"kind": kind, **locator}, topic)


def test_retrieval_preserves_relevant_evidence_formats():
    deck = example("a", "DBSCAN.pptx", "slide", "Density-based clustering", "DBSCAN groups points according to local neighborhood density.", slide=9)
    pdf = example("b", "metrics.pdf", "pdf", "Cluster evaluation", "Silhouette compares cohesion with the nearest competing cluster.", page=6)
    video = example("c", "clustering.vtt", "transcript", "Clustering lecture 2",
                    "Partitioning methods fix the requested number of clusters in advance.", start_seconds=83.22, end_seconds=101.0)
    padding = [example(str(i), f"paper{i}.pdf", "pdf", "Clustering", "This example describes clustering and local density.", page=i)
               for i in range(1, 7)]
    tutor = Tutor(HybridIndex([deck, pdf, video, *padding]), evidence_per_part=4)
    hits = [Hit(block, .03) for block in [pdf, *padding, deck, video]]
    anchors = tutor._diversify([], hits, "explain")
    assert {item.locator["kind"] for item in anchors} == {"slide", "pdf", "transcript"}


def test_visual_budget_keeps_the_deck_and_pdf_page(tmp_path):
    for name in ("slide.png", "embedded.png", "page.png"):
        (tmp_path / name).write_bytes(b"image fixture")
    deck = Evidence("d", "ml", "d.pptx", "slide", "Slide", "Diagram", {"kind": "slide"}, assets=(
        {"path": "embedded.png", "depiction": "embedded_image"}, {"path": "slide.png", "depiction": "slide_render"},
    ))
    pdf = Evidence("p", "ml", "p.pdf", "slide", "Page", "Formula", {"kind": "pdf"}, assets=(
        {"path": "page.png", "depiction": "page_render"},
    ))
    backend = type("Vision", (), {"vision": True})()
    tutor = Tutor(HybridIndex([deck, pdf]), backend, assets_dir=tmp_path)
    paths, ids = tutor._images(AskRequest("ml", "Compare the diagram and formula"), {0: [deck, pdf]})
    assert [path.name for path in paths] == ["slide.png", "page.png"]
    assert ids == {"d", "p"}
