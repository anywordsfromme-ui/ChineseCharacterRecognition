from pathlib import Path
import gradio as gr
from studio.inference import available_models, load_model, model_info, predict, predict_crop
from studio.segmentation import segment_image
import time

ROOT = Path(__file__).resolve().parent
MODELS = available_models()
DEFAULT_MODEL = MODELS[0] if MODELS else "cnn"
CSS = """
.gradio-container{background:radial-gradient(ellipse at 15% 0%,#242047 0,transparent 40%),#0b0d14!important;color:#eef0fa!important}
.block,.panel{background:#141722!important;border:1px solid #272b3a!important;border-radius:18px!important}
.title{font-size:34px;font-weight:750;letter-spacing:-1px}.muted{color:#9ba2b8}
.result-char{font-size:88px;line-height:1.1;text-align:center;color:#c9b9ff}
"""


def run(image, model_name):
    try:
        gray, preds, ms, resized, normalized = predict(image, model_name)
        char, confidence, index = preds[0]
        tops = "\n".join(f"{i}. {c} — {p*100:.2f}%" for i, (c,p,_) in enumerate(preds, 1))
        summary = f"{char}\nConfidence: {confidence*100:.2f}% · Unicode: U+{ord(char):04X} · Class: {index} · {ms:.1f} ms"
        gallery = [(gray, "Grayscale"), (resized, "Resized + padded (64×64)"), (normalized, "Normalized model input")]
        return summary, tops, gallery, model_info(model_name), ""
    except Exception as e:
        return "—", "—", [], model_info(model_name) if model_name in MODELS else "Модель недоступна", f"Ошибка: {e}"


def compare(image):
    if not image or not all(n in MODELS for n in ("cnn", "resnet")):
        return "Сравнение недоступно: обе модели должны иметь checkpoint."
    try:
        rows=[]
        for name in ("cnn", "resnet"):
            _, p, ms, _, _ = predict(image, name)
            rows.append(f"**{name.upper()}**: {p[0][0]} · {p[0][1]*100:.2f}% · {ms:.1f} ms")
        rows.append("Совпадают" if rows[0].split(':')[1].split('·')[0].strip()==rows[1].split(':')[1].split('·')[0].strip() else "Предсказания различаются")
        return "\n\n".join(rows)
    except Exception as e:
        return f"Ошибка сравнения: {e}"


def run_multi(image, model_name, order, override):
    try:
        t0=time.perf_counter()
        annotated, regions, detected_order = segment_image(image, order)
        segmentation_ms=(time.perf_counter()-t0)*1000
        if not regions:
            return "", "Символы не обнаружены. Попробуйте изображение с более контрастным текстом.", annotated, [], "", ""
        sequence=list(range(len(regions)))
        if override and override.strip():
            try:
                requested=[int(v.strip())-1 for v in override.split(",")]
                if sorted(requested)!=sequence: raise ValueError()
                sequence=requested
            except Exception:
                return "", "Порядок задаётся номерами через запятую, каждый номер ровно один раз (например: 2,1,3).", annotated, [], "", ""
        rows=[]; gallery=[]; recognition_ms=0
        for idx in sequence:
            x1,y1,x2,y2,crop=regions[idx]
            preds,ms=predict_crop(crop,model_name); recognition_ms+=ms
            char,confidence,_=preds[0]
            rows.append((idx+1,char,confidence,x1,y1,x2,y2))
            gallery.append((crop,f"#{idx+1} · {char} · {confidence*100:.1f}%"))
        text="".join(r[1] for r in rows)
        table="| № | Character | Confidence | Position (x, y) |\n|---:|:---:|---:|---:|\n"+"\n".join(f"| {i} | {c} | {p*100:.2f}% | {x}, {y} |" for i,c,p,x,y,_,_ in rows)
        avg=sum(r[2] for r in rows)/len(rows)
        metrics=f"Обнаружено: {len(regions)} · Успешно распознано: {len(rows)} · Средняя confidence: {avg*100:.2f}% · Сегментация: {segmentation_ms:.1f} ms · Inference: {recognition_ms:.1f} ms · Всего: {segmentation_ms+recognition_ms:.1f} ms · Порядок: {detected_order}"
        return text,table,annotated,gallery,metrics,", ".join(str(i) for i in sequence)
    except Exception as e:
        return "",f"Ошибка: {e}",None,[],"",""


def recognize_selected(image, model_name, selection):
    try:
        _, regions, _=segment_image(image)
        idx=int(selection)-1
        x1,y1,x2,y2,crop=regions[idx]
        preds,ms=predict_crop(crop,model_name)
        return f"{preds[0][0]} · {preds[0][1]*100:.2f}% · {ms:.1f} ms",crop
    except Exception as e: return f"Ошибка: {e}",None

with gr.Blocks(css=CSS, title="Chinese Character Recognition Studio", theme=gr.themes.Base()) as demo:
    gr.Markdown("# Chinese Character Recognition Studio\nЛокальная студия распознавания рукописных китайских иероглифов на обученных моделях.", elem_classes="title")
    with gr.Row():
        selector=gr.Dropdown(choices=MODELS, value=DEFAULT_MODEL if MODELS else None, label="Архитектура", interactive=bool(MODELS))
        status=gr.Markdown(model_info(DEFAULT_MODEL) if MODELS else "Модели не найдены")
    with gr.Tabs():
      with gr.Tab("Single Character Recognition"):
       with gr.Row():
        with gr.Column(scale=1):
            inp=gr.Image(type="pil", sources=["upload","clipboard"], image_mode="RGBA", height=360, label="Изображение или рисунок (вставка поддерживается)" )
            with gr.Row():
                button=gr.Button("Распознать", variant="primary")
                clear=gr.ClearButton([inp])
            examples=[str(p) for p in sorted((ROOT/"demo/samples").glob("*.png"))[:8]]
            if examples: gr.Examples(examples=examples, inputs=inp, label="Примеры проекта")
        with gr.Column(scale=1):
            result=gr.Textbox(label="Распознанный символ · confidence · Unicode · класс · время", lines=3, elem_classes="result-char")
            top=gr.Textbox(label="Top-5 вероятностей", lines=6)
            err=gr.Markdown()
            stages=gr.Gallery(label="Фактический preprocessing: grayscale · 64×64 tensor", columns=2, height=240)
      with gr.Tab("Multi-Character Recognition"):
        with gr.Row():
          multi_image=gr.Image(type="pil",sources=["upload","clipboard"],label="Изображение с текстом",height=340)
          with gr.Column():
            order=gr.Radio(["auto","horizontal","vertical"],value="auto",label="Reading order")
            multi_btn=gr.Button("Detect and recognize",variant="primary")
            recognized=gr.Textbox(label="Recognized Chinese Text",lines=2,elem_classes="result-char")
            copy=gr.Button("Copy Text")
            editable_order=gr.Textbox(label="Порядок областей (номера через запятую)",placeholder="Оставьте пустым для автоматического порядка")
            multi_metrics=gr.Markdown()
        multi_table=gr.Markdown()
        detection=gr.Image(label="Character Detection · Bounding Boxes")
        characters=gr.Gallery(label="Individual Characters",columns=6,height=240)
        with gr.Row():
            selected=gr.Dropdown(label="Выбрать область для повторного распознавания")
            retry=gr.Button("Распознать выбранный crop")
            retry_result=gr.Markdown()
            retry_crop=gr.Image(label="Выбранный crop")
    with gr.Accordion("Сравнение CNN и ResNet", open=False, visible=all(n in MODELS for n in ("cnn","resnet"))):
        cmp=gr.Markdown()
        cmp_btn=gr.Button("Сравнить обе модели")
    button.click(run,[inp,selector],[result,top,stages,status,err])
    cmp_btn.click(compare,inp,cmp)
    selector.change(lambda n: model_info(n), selector, status)
    multi_btn.click(run_multi,[multi_image,selector,order,editable_order],[recognized,multi_table,detection,characters,multi_metrics,editable_order])
    multi_btn.click(lambda image: gr.update(choices=[str(i) for i in range(1,len(segment_image(image)[1])+1)],value="1"),multi_image,selected)
    retry.click(recognize_selected,[multi_image,selector,selected],[retry_result,retry_crop])
    copy.click(None,recognized,None,js="(text) => {navigator.clipboard.writeText(text); return []}")

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1")
