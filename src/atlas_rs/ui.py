"""A small web page to try an index by hand."""
import json

from ._extras import need


def create_ui(atlas):
    gr = need("gradio", "ui")

    facets = atlas.engine.facets(50)
    choices = {f: v["values"] for f, v in facets.items() if v["type"] == "values" and v["values"]}
    ranges = {f: v for f, v in facets.items() if v["type"] == "range"}
    names, bounds = list(choices)[:4], list(ranges)[:2]

    def filters(values):
        out = {n: v for n, v in zip(names, values) if v}
        rest = values[len(names):]
        for i, n in enumerate(bounds):
            try:
                r = {k: float(x) for k, x in zip(("min", "max"), rest[2 * i:2 * i + 2]) if (x or "").strip()}
            except ValueError:
                raise gr.Error(f"{n}: type a number, or leave it empty") from None
            if r:
                out[n] = r
        return out

    def search(query, mode, k, *values):
        if not query.strip():
            raise gr.Error("Type a query first")
        r = atlas.engine.search(query, int(k), filters(values), mode)
        return atlas._table(r), json.dumps([{"title": x["title"], "why": x["why"]} for x in r[:3]], indent=1,
                                           ensure_ascii=False)

    def recommend(ids, k):
        liked = [x.strip() for x in ids.replace("\n", ",").split(",") if x.strip()]
        try:
            return atlas.recommend(liked, int(k))
        except (KeyError, ValueError) as e:
            raise gr.Error(str(e.args[0])) from e

    with gr.Blocks(title="Atlas RS", analytics_enabled=False) as page:
        gr.Markdown(f"## Atlas RS\n{len(atlas):,} products, model `{atlas.plan.model}`, 1-bit RaBitQ")
        with gr.Tab("Search"):
            q = gr.Textbox(label="What are you looking for?", placeholder="waterproof hiking boots")
            with gr.Row():
                mode = gr.Radio(["hybrid", "bm25", "dense"], value="hybrid", label="Ranking")
                k = gr.Slider(1, 50, 10, step=1, label="Results")
            inputs = []
            with gr.Row():
                for n in names:
                    inputs.append(gr.Dropdown(choices[n], label=n, multiselect=True))
            with gr.Row():  # text boxes, because an empty number box is sent as 0
                for n in bounds:
                    inputs += [gr.Textbox(label=f"{n}, {end}", placeholder="any") for end in ("min", "max")]
            go = gr.Button("Search", variant="primary")
            table = gr.Dataframe(label="Products", wrap=True)
            why = gr.Code(label="Why the first three matched", language="json")
            for event in (go.click, q.submit):
                event(search, [q, mode, k, *inputs], [table, why])
        with gr.Tab("Recommend"):
            ids = gr.Textbox(label="Product ids the person liked, oldest first, separated by commas")
            n = gr.Slider(1, 50, 10, step=1, label="Results")
            go2 = gr.Button("Recommend", variant="primary")
            out = gr.Dataframe(label="Products", wrap=True)
            go2.click(recommend, [ids, n], out)
    return page
