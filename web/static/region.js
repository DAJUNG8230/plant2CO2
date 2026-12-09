"use strict";
const region = (() => {
  const stage = document.getElementById("compareStage");
  const layer = document.getElementById("regionLayer");
  const box = document.getElementById("regionBox");
  const glow = document.getElementById("regionGlow");
  const message = document.getElementById("regionResult");
  const clearButton = document.getElementById("regionClear");
  const ctx = glow.getContext("2d");
  let sums, currentData;
  let width, height, vegetation, visited, queue, areaPerPixel;
  let anchor, pointer, selected, version = 0, highlighted = false;
  function clearBox() {
    anchor = pointer = selected = null;
    box.hidden = true;
    clearButton.disabled = true;
    message.textContent = "框選影像後顯示選區像素與各類文獻參考量。";
  }
  function reset() {
    version++;
    clearBox();
    layer.hidden = true;
    sums = vegetation = visited = queue = null;
    highlighted = false;
    glow.width = glow.height = 1;
  }
  function layout() {
    if (layer.hidden) return;
    const scale = Math.min(stage.clientWidth / width, stage.clientHeight / height);
    layer.style.width = width * scale + "px";
    layer.style.height = height * scale + "px";
  }
  new ResizeObserver(layout).observe(stage);
  async function load(data) {
    reset();
    const revision = version;
    const img = new Image();
    currentData=data;
    if(!data.class_id_mask_url)throw Error("此版本缺少原始ID遮罩，請重新分析");
    img.src = data.class_id_mask_url;
    await img.decode();
    if (revision !== version) return;
    width = glow.width = img.naturalWidth;
    height = glow.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    ctx.clearRect(0, 0, width, height);
    const vegetationIds = new Set(data.class_stats.filter(c=>c.is_vegetation).map(c=>c.id));
    vegetation = new Uint8Array(width * height);
    for (let i = 0; i < vegetation.length; i++) {
      const j = i * 4;
      vegetation[i] = vegetationIds.has(rgba[j]);
    }
    sums = new Float64Array((width + 1) * (height + 1));
    for (let y = 0; y < height; y++) {
      let row = 0;
      for (let x = 0; x < width; x++) {
        row += vegetation[y * width + x];
        const i = (y + 1) * (width + 1) + x + 1;
        sums[i] = sums[i - width - 1] + row;
      }
    }
    visited = new Uint8Array(vegetation.length);
    queue = new Int32Array(vegetation.length);
    areaPerPixel = (data.gsd_cm_per_pixel / 100) ** 2;

    layer.hidden = false;
    layout();
  }
  function point(event) {
    const r = layer.getBoundingClientRect();
    return [
      Math.max(0, Math.min(width - 1, Math.floor((event.clientX-r.left)*width/r.width))),
      Math.max(0, Math.min(height - 1, Math.floor((event.clientY-r.top)*height/r.height)))
    ];
  }
  function hideGlow() {
    if (!highlighted) return;
    ctx.clearRect(0, 0, width, height);
    visited.fill(0);
    highlighted = false;
  }
  function hover(x, y) {
    const start = y * width + x;
    if (visited[start]) return;
    hideGlow();
    if (!vegetation[start]) return;
    let head = 0, tail = 0;
    function add(i) {
      if (vegetation[i] && !visited[i]) {
        visited[i] = 1;
        queue[tail++] = i;
      }
    }
    add(start);
    let minX=x, maxX=x, minY=y, maxY=y;
    while (head < tail) {
      const i = queue[head++], col = i % width, row = Math.floor(i / width);
      minX=Math.min(minX,col); maxX=Math.max(maxX,col);
      minY=Math.min(minY,row); maxY=Math.max(maxY,row);
      if (col > 0) add(i-1);
      if (col+1 < width) add(i+1);
      if (row > 0) add(i-width);
      if (row+1 < height) add(i+width);
    }
    const pixels = ctx.createImageData(maxX-minX+1, maxY-minY+1);
    for (let k=0; k<tail; k++) {
      const i=queue[k];
      const j=((Math.floor(i/width)-minY)*pixels.width+i%width-minX)*4;
      pixels.data[j]=190; pixels.data[j+1]=255; pixels.data[j+2]=80; pixels.data[j+3]=170;
    }
    ctx.putImageData(pixels,minX,minY);
    highlighted=true;
  }
  function drawBox(end) {
    const left=Math.min(anchor[0],end[0]), top=Math.min(anchor[1],end[1]);
    const right=Math.max(anchor[0],end[0])+1, bottom=Math.max(anchor[1],end[1])+1;
    selected={left,top,right,bottom};
    Object.assign(box.style,{left:100*left/width+"%",top:100*top/height+"%",
      width:100*(right-left)/width+"%",height:100*(bottom-top)/height+"%"});
    box.hidden=false;
    const stride = width + 1;
    const count = sums[bottom*stride+right] - sums[top*stride+right]
                - sums[bottom*stride+left] + sums[top*stride+left];
    const area = count * areaPerPixel;
    const format = n => n.toLocaleString("zh-TW", {maximumSignificantDigits: 6});
    message.textContent = "選區植被 " + format(count) + " px；投影面積 " + format(area) + " m²。年度文獻參考量依各類分項計算，不提供舊係數總量。";

  }
  layer.onpointerdown = event => {
    if (event.button !== 0 || pointer != null) return;
    hideGlow();
    pointer=event.pointerId;
    layer.setPointerCapture(pointer);
    anchor=point(event);
    drawBox(anchor);

  };
  layer.onpointermove = event => {
    if (pointer == null) hover(...point(event));
    else if (event.pointerId === pointer) drawBox(point(event));
  };
  layer.onpointerleave = hideGlow;
  layer.onpointercancel = clearBox;
  layer.onpointerup = event => {
    if (event.pointerId !== pointer) return;
    drawBox(point(event));
    anchor=pointer=null;
    clearButton.disabled=false;
    literatureUI.selectRegion(currentData,[selected.left,selected.top,selected.right-selected.left,selected.bottom-selected.top]);
  };
  clearButton.onclick=()=>{clearBox();if(currentData)literatureUI.recalc(currentData).then(a=>{currentData.literature_analysis=a;literatureUI.show(currentData);}).catch(e=>{message.textContent=e.message;});};
  return {load,reset};
})();

