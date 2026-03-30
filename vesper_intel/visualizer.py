"""
vesper_election_intel/visualizer.py
======================================
LAYER 4 — Geospatial Visualization: Folium-based interactive HTML maps.
Produces two map types:
  1. Heatmap — vote density for a specific candidate across the city.
  2. Cluster Map — colored markers per AI cluster with info popups.
"""

from __future__ import annotations

import json
from pathlib import Path

import folium
import pandas as pd
from folium.plugins import HeatMap
from loguru import logger

from .config import TARGET_CONFIG, MAP_CONFIG, OUTPUTS_DIR
from .processor import build_candidate_focus_metrics


# Cluster color palette (up to 10 clusters)
_CLUSTER_COLORS: list[str] = [
    "red", "blue", "green", "purple", "orange",
    "darkred", "lightblue", "darkgreen", "cadetblue", "pink",
]

# leaflet-heat plugin — embedded inline so the report works offline / without CDN
_LEAFLET_HEAT_JS = (
    "/*\n (c) 2014, Vladimir Agafonkin\n simpleheat + Leaflet.heat (bundled inline)\n*/\n"
    '!function(){"use strict";function t(i){return this instanceof t?(this._canvas=i="string"==typeof i'
    '?document.getElementById(i):i,this._ctx=i.getContext("2d"),this._width=i.width,this._height=i.height,'
    'this._max=1,void this.clear()):new t(i)}t.prototype={defaultRadius:25,defaultGradient:{.4:"blue",.6:"cyan",'
    '.7:"lime",.8:"yellow",1:"red"},data:function(t,i){return this._data=t,this},max:function(t){return this._max=t,'
    'this},add:function(t){return this._data.push(t),this},clear:function(){return this._data=[],this},radius:function(t,i)'
    '{i=i||15;var a=this._circle=document.createElement("canvas"),s=a.getContext("2d"),e=this._r=t+i;return a.width=a.height=2*e,'
    's.shadowOffsetX=s.shadowOffsetY=200,s.shadowBlur=i,s.shadowColor="black",s.beginPath(),s.arc(e-200,e-200,t,0,2*Math.PI,!0),'
    's.closePath(),s.fill(),this},gradient:function(t){var i=document.createElement("canvas"),a=i.getContext("2d"),'
    's=a.createLinearGradient(0,0,0,256);i.width=1,i.height=256;for(var e in t)s.addColorStop(e,t[e]);return a.fillStyle=s,'
    'a.fillRect(0,0,1,256),this._grad=a.getImageData(0,0,1,256).data,this},draw:function(t){this._circle||this.radius(this.defaultRadius),'
    'this._grad||this.gradient(this.defaultGradient);var i=this._ctx;i.clearRect(0,0,this._width,this._height);for(var a,s=0,e=this._data.length;'
    'e>s;s++)a=this._data[s],i.globalAlpha=Math.max(a[2]/this._max,t||.05),i.drawImage(this._circle,a[0]-this._r,a[1]-this._r);'
    'var n=i.getImageData(0,0,this._width,this._height);return this._colorize(n.data,this._grad),i.putImageData(n,0,0),this},'
    '_colorize:function(t,i){for(var a,s=3,e=t.length;e>s;s+=4)a=4*t[s],a&&(t[s-3]=i[a],t[s-2]=i[a+1],t[s-1]=i[a+2])}}'
    ',window.simpleheat=t}(),'
    'L.HeatLayer=(L.Layer?L.Layer:L.Class).extend({initialize:function(t,i){this._latlngs=t,L.setOptions(this,i)},'
    'setLatLngs:function(t){return this._latlngs=t,this.redraw()},addLatLng:function(t){return this._latlngs.push(t),this.redraw()},'
    'setOptions:function(t){return L.setOptions(this,t),this._heat&&this._updateOptions(),this.redraw()},'
    'redraw:function(){return!this._heat||this._frame||this._map._animating||(this._frame=L.Util.requestAnimFrame(this._redraw,this)),this},'
    'onAdd:function(t){this._map=t,this._canvas||this._initCanvas(),t._panes.overlayPane.appendChild(this._canvas),'
    't.on("moveend",this._reset,this),t.options.zoomAnimation&&L.Browser.any3d&&t.on("zoomanim",this._animateZoom,this),this._reset()},'
    'onRemove:function(t){t.getPanes().overlayPane.removeChild(this._canvas),t.off("moveend",this._reset,this),'
    't.options.zoomAnimation&&t.off("zoomanim",this._animateZoom,this)},addTo:function(t){return t.addLayer(this),this},'
    '_initCanvas:function(){var t=this._canvas=L.DomUtil.create("canvas","leaflet-heatmap-layer leaflet-layer"),'
    'i=L.DomUtil.testProp(["transformOrigin","WebkitTransformOrigin","msTransformOrigin"]);t.style[i]="50% 50%";'
    'var a=this._map.getSize();t.width=a.x,t.height=a.y;var s=this._map.options.zoomAnimation&&L.Browser.any3d;'
    'L.DomUtil.addClass(t,"leaflet-zoom-"+(s?"animated":"hide")),this._heat=simpleheat(t),this._updateOptions()},'
    '_updateOptions:function(){this._heat.radius(this.options.radius||this._heat.defaultRadius,this.options.blur),'
    'this.options.gradient&&this._heat.gradient(this.options.gradient),this.options.max&&this._heat.max(this.options.max)},'
    '_reset:function(){var t=this._map.containerPointToLayerPoint([0,0]);L.DomUtil.setPosition(this._canvas,t);'
    'var i=this._map.getSize();this._heat._width!==i.x&&(this._canvas.width=this._heat._width=i.x),'
    'this._heat._height!==i.y&&(this._canvas.height=this._heat._height=i.y),this._redraw()},'
    '_redraw:function(){var t,i,a,s,e,n,h,o,r,d=[],_=this._heat._r,l=this._map.getSize(),'
    'm=new L.Bounds(L.point([-_,-_]),l.add([_,_])),c=void 0===this.options.max?1:this.options.max,'
    'u=void 0===this.options.maxZoom?this._map.getMaxZoom():this.options.maxZoom,'
    'f=1/Math.pow(2,Math.max(0,Math.min(u-this._map.getZoom(),12))),g=_/2,p=[],v=this._map._getMapPanePos(),'
    'w=v.x%g,y=v.y%g;for(t=0,i=this._latlngs.length;i>t;t++)if(a=this._map.latLngToContainerPoint(this._latlngs[t]),'
    'm.contains(a)){e=Math.floor((a.x-w)/g)+2,n=Math.floor((a.y-y)/g)+2;'
    'var x=void 0!==this._latlngs[t].alt?this._latlngs[t].alt:void 0!==this._latlngs[t][2]?+this._latlngs[t][2]:1;'
    'r=x*f,p[n]=p[n]||[],s=p[n][e],s?(s[0]=(s[0]*s[2]+a.x*r)/(s[2]+r),s[1]=(s[1]*s[2]+a.y*r)/(s[2]+r),s[2]+=r)'
    ':p[n][e]=[a.x,a.y,r]}for(t=0,i=p.length;i>t;t++)if(p[t])for(h=0,o=p[t].length;o>h;h++)s=p[t][h],'
    's&&d.push([Math.round(s[0]),Math.round(s[1]),Math.min(s[2],c)]);this._heat.data(d).draw(this.options.minOpacity),this._frame=null},'
    '_animateZoom:function(t){var i=this._map.getZoomScale(t.zoom),a=this._map._getCenterOffset(t.center)._multiplyBy(-i)'
    '.subtract(this._map._getMapPanePos());L.DomUtil.setTransform?L.DomUtil.setTransform(this._canvas,a,i)'
    ':this._canvas.style[L.DomUtil.TRANSFORM]=L.DomUtil.getTranslateString(a)+" scale("+i+")"}})'
    ',L.heatLayer=function(t,i){return new L.HeatLayer(t,i)};'
)

# Cyber-Military palette — Intel Report exclusive
_CYBER_CLUSTER_COLORS: list[str] = [
    "#39ff14",  # C0 — Neon Green
    "#ffb300",  # C1 — Amber
    "#00cfff",  # C2 — Electric Blue
    "#ff3366",  # C3 — Hot Red
    "#bf5fff",  # C4 — Violet
    "#ff6600",  # C5 — Orange
    "#00ffcc",  # C6 — Mint Cyan
    "#ff1493",  # C7 — Deep Pink
    "#adff2f",  # C8 — Yellow Green
    "#ff4500",  # C9 — Orange Red
]

_CYBER_REPORT_CSS = """
<style>
/* ── VESPER INTEL REPORT — Cyber-Military UI ── */
:root {
  --bg-dark:    #0a0a0a;
  --bg-surface: #141414;
  --bg-card:    #1a1a1a;
  --border:     #262626;
  --border-lit: #383838;
  --text-hi:    #e8e8e8;
  --text-lo:    #666;
  --neon:       #39ff14;
  --amber:      #ffb300;
  --electric:   #00cfff;
  --danger:     #ff3366;
  --sidebar-w:  310px;
}
#vesper-sidebar {
  position: fixed; top: 0; left: 0;
  width: var(--sidebar-w); height: 100vh; overflow-y: auto;
  z-index: 9999;
  background: rgba(10,10,10,0.90);
  backdrop-filter: blur(14px);
  border-right: 1px solid var(--border-lit);
  color: var(--text-hi);
  font-family: 'Courier New', monospace; font-size: 12px;
  scrollbar-width: thin; scrollbar-color: var(--border-lit) transparent;
}
.sb-head {
  padding: 14px 16px 10px;
  background: linear-gradient(160deg, #0a0a0a 0%, #121212 100%);
  border-bottom: 1px solid var(--neon);
}
.sb-logo { font-size: 9px; letter-spacing: 3px; color: var(--neon); }
.sb-title { font-size: 14px; font-weight: bold; margin: 3px 0 1px; }
.sb-sub { font-size: 10px; color: var(--text-lo); letter-spacing: 1px; }
.sb-sec { padding: 11px 15px; border-bottom: 1px solid var(--border); }
.sb-label {
  font-size: 9px; letter-spacing: 2px; text-transform: uppercase;
  color: var(--text-lo); margin-bottom: 9px;
}
/* KPI grid */
.kpi-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 7px; }
.kpi-card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 5px; padding: 8px 5px; text-align: center;
}
.kpi-lbl { font-size: 8px; color: var(--text-lo); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
.kpi-val { font-size: 13px; font-weight: bold; color: var(--neon); }
.kpi-val.am { color: var(--amber); }
.kpi-val.el { color: var(--electric); }
/* Input */
#cfi {
  width: 100%; background: var(--bg-card); border: 1px solid var(--border-lit);
  border-radius: 4px; color: var(--text-hi); padding: 6px 8px;
  font-family: 'Courier New', monospace; font-size: 12px; margin-bottom: 6px; box-sizing: border-box;
}
#cfi:focus { outline: none; border-color: var(--neon); box-shadow: 0 0 6px rgba(57,255,20,.25); }
#cfi::placeholder { color: var(--text-lo); }
#intel-clear { width: 100%; background: transparent; border: 1px solid var(--border-lit); border-radius: 4px;
  color: var(--text-lo); padding: 5px; font-family: 'Courier New', monospace; font-size: 11px;
  cursor: pointer; transition: border-color .15s, color .15s; }
#intel-clear:hover { border-color: var(--danger); color: var(--danger); }
/* Stat rows */
.sr { margin-bottom: 3px; }
.sv { color: var(--text-hi); font-weight: bold; }
.sp { color: var(--neon); }
.sn { color: var(--danger); }
/* Layer toggle */
.lyr { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; cursor: pointer; font-size: 12px; }
.lyr input[type=checkbox] { accent-color: var(--neon); width: 13px; height: 13px; }
/* Cluster legend */
.ci {
  display: flex; align-items: center; gap: 8px; margin-bottom: 5px;
  padding: 5px 7px; background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 4px; font-size: 11px;
}
.cd { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
/* Candidate list */
#intel-clist { max-height: 190px; overflow-y: auto; scrollbar-width: thin; scrollbar-color: var(--border-lit) transparent; }
.ci-row { padding: 4px 5px; cursor: pointer; border-radius: 3px; margin-bottom: 2px; }
.ci-row:hover { background: var(--bg-card); }
.ci-row.active { background: rgba(57,255,20,.08); border: 1px solid rgba(57,255,20,.25); }
/* Popup dark theme */
.vp .leaflet-popup-content-wrapper {
  background: #0a0a0a; border: 1px solid #2a2a2a; border-radius: 7px;
  padding: 0; box-shadow: 0 6px 24px rgba(0,0,0,.9);
}
.vp .leaflet-popup-tip { background: #0a0a0a; }
.vp .leaflet-popup-content { margin: 0; }
/* Leaflet tooltip dark */
.leaflet-tooltip {
  background: rgba(10,10,10,.92); border: 1px solid #2a2a2a;
  color: #ccc; font-family: 'Courier New', monospace; font-size: 11px;
  border-radius: 4px; box-shadow: 0 2px 8px rgba(0,0,0,.7);
}
.leaflet-tooltip-top::before { border-top-color: #2a2a2a; }
</style>
"""


def _base_map() -> folium.Map:
    """
    Initialize a Folium base map centered on Maricá, RJ.

    Returns
    -------
    folium.Map
        Configured base map instance.
    """
    return folium.Map(
        location=[TARGET_CONFIG.fallback_lat, TARGET_CONFIG.fallback_lon],
        zoom_start=MAP_CONFIG.default_zoom,
        tiles=MAP_CONFIG.tile_style,
        attr="© CartoDB © OpenStreetMap",
        prefer_canvas=True,
    )


def generate_heatmap(
    df: pd.DataFrame,
    candidate_name: str,
    ano: int = 2024,
    turno: int = 1,
    output_path: Path | None = None,
) -> Path:
    """
    Generate a vote-density heatmap for a specific candidate.

    The heatmap intensity is proportional to the candidate's vote count
    in each polling section. Sections without geocoordinates are skipped.

    Parameters
    ----------
    df : pd.DataFrame
        Processed DataFrame (must include 'latitude', 'longitude', 'votos',
        'nome_candidato', 'ano', 'turno').
    candidate_name : str
        Exact or partial candidate name to filter (case-insensitive).
    ano : int
        Target election year. Default: 2024.
    turno : int
        Election round. Default: 1.
    output_path : Path, optional
        Output HTML file path. Auto-generated if None.

    Returns
    -------
    Path
        Absolute path to the saved HTML heatmap file.

    Raises
    ------
    ValueError
        If the candidate is not found or coordinate columns are missing.
    """
    _require_geo_columns(df)

    # Accept either candidate name (text) or candidate number (e.g. "13")
    name_match = df["nome_candidato"].str.contains(candidate_name, case=False, na=False)
    number_match = (
        df["numero_candidato"].astype(str).str.contains(candidate_name, case=False, na=False)
        if "numero_candidato" in df.columns
        else False
    )
    mask = (name_match | number_match) & (df["ano"] == ano) & (df["turno"] == turno)
    filtered = df[mask].copy()

    if filtered.empty:
        raise ValueError(
            f"No data found for candidate matching '{candidate_name}' "
            f"in ano={ano}, turno={turno}. "
            f"Available candidates: {df['nome_candidato'].unique()[:10].tolist()}"
        )

    matched_name = filtered["nome_candidato"].iloc[0]
    total_votes = int(filtered["votos"].sum())
    logger.info(
        f"Generating heatmap | Candidate: '{matched_name}' | "
        f"Sections: {len(filtered)} | Total votes: {total_votes:,}"
    )

    valid = filtered.dropna(subset=["latitude", "longitude"])
    heat_data = [
        [row["latitude"], row["longitude"], row["votos"]]
        for _, row in valid.iterrows()
        if row["votos"] > 0
    ]

    fmap = _base_map()

    HeatMap(
        data=heat_data,
        radius=MAP_CONFIG.heatmap_radius,
        blur=MAP_CONFIG.heatmap_blur,
        min_opacity=0.4,
        gradient={0.2: "blue", 0.5: "lime", 0.8: "yellow", 1.0: "red"},
        name=f"Vote density — {matched_name}",
    ).add_to(fmap)

    # Candidate-focused green/red layer on top of heat density.
    metrics = build_candidate_focus_metrics(df, ano=ano, turno=turno)
    section_candidate = metrics["section_candidate"]
    municipality_candidate = metrics["municipality_candidate"]
    section_focus = section_candidate[section_candidate["nome_candidato"] == matched_name].copy()
    municipal_focus = municipality_candidate[
        municipality_candidate["nome_candidato"] == matched_name
    ]

    max_votes = float(section_focus["votos"].max()) if not section_focus.empty else 1.0
    fg_focus = folium.FeatureGroup(name=f"Performance {matched_name}", show=True)
    fmap.add_child(fg_focus)

    for row in section_focus.itertuples(index=False):
        if pd.isna(row.latitude) or pd.isna(row.longitude):
            continue
        intensity = max(0.1, min(float(row.votos) / max_votes, 1.0)) if max_votes > 0 else 0.1
        color = _performance_color(bool(row.is_green), intensity)
        folium.CircleMarker(
            location=[float(row.latitude), float(row.longitude)],
            radius=6.5 + (3.5 * intensity),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.82,
            weight=1.1,
            tooltip=(
                f"Seção {row.secao_id} | "
                f"{'forte' if bool(row.is_green) else 'perdendo'} | "
                f"{int(row.votos):,} votos"
            ),
        ).add_to(fg_focus)

    if not municipal_focus.empty:
        mrow = municipal_focus.iloc[0]
        focus_panel = f"""
        <div style="
            position: fixed; top: 62px; right: 12px; width: 290px;
            z-index: 9999; background: rgba(0,0,0,0.80); color:#f5f5f5;
            border:1px solid #555; border-radius:8px; padding:10px 12px;
            font-family:monospace; font-size:12px;">
            <b>Foco por candidato</b><br/>
            <span>{matched_name}</span>
            <hr style="border-color:#444; margin:8px 0;"/>
            <div>Média vote_share: <b>{float(mrow['avg_vote_share_pct']):.2f}%</b></div>
            <div>Média votos/seção: <b>{float(mrow['avg_votes_per_section']):.0f}</b></div>
            <div>% seções vencidas: <b>{float(mrow['win_sections_pct']):.2f}%</b></div>
            <div style="margin-top:6px; color:#86efac;">Verde: acima da média municipal</div>
            <div style="color:#fca5a5;">Vermelho: abaixo da média municipal</div>
        </div>
        """
        fmap.get_root().html.add_child(folium.Element(focus_panel))

    # Title overlay
    title_html = f"""
    <div style="
        position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
        background: rgba(0,0,0,0.75); color: #fff; padding: 10px 20px;
        border-radius: 8px; font-family: monospace; font-size: 14px;
        z-index: 9999; border: 1px solid #555; white-space: nowrap;
    ">
        🗳️ <b>Vesper Election Intel</b> |
        {matched_name} | {ano} T{turno} |
        <b>{total_votes:,} votes</b> across Maricá/RJ
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title_html))
    folium.LayerControl().add_to(fmap)

    out_path = output_path or (
        OUTPUTS_DIR / f"heatmap_{matched_name.replace(' ', '_')}_{ano}_T{turno}.html"
    )
    fmap.save(str(out_path))
    logger.success(f"Heatmap saved → {out_path}")
    return out_path


def generate_cluster_map(
    df: pd.DataFrame,
    focus_df: pd.DataFrame | None = None,
    candidate_name: str | None = None,
    ano: int = 2024,
    turno: int = 1,
    output_path: Path | None = None,
) -> Path:
    """
    Generate a cluster map with colored markers per AI-assigned cluster.

    Each marker shows polling place name, cluster label, and dominant candidates
    in a popup tooltip. Requires 'cluster' and 'cluster_label' columns from
    the clustering module.

    Parameters
    ----------
    df : pd.DataFrame
        Labeled DataFrame with 'cluster', 'cluster_label', 'latitude',
        'longitude', 'nome_local_votacao', 'secao_id' columns.
    output_path : Path, optional
        Output HTML path. Auto-generated if None.

    Returns
    -------
    Path
        Absolute path to the saved HTML cluster map.

    Raises
    ------
    ValueError
        If required columns are missing from the DataFrame.
    """
    _require_geo_columns(df)
    _require_columns(df, ["cluster", "cluster_label", "secao_id"])

    logger.info(
        f"Generating cluster map | "
        f"Sections: {len(df)} | "
        f"Clusters: {df['cluster'].nunique()}"
    )

    fmap = _base_map()
    cluster_groups: dict[int, folium.FeatureGroup] = {}

    for cluster_id in sorted(df["cluster"].unique()):
        color = _CLUSTER_COLORS[cluster_id % len(_CLUSTER_COLORS)]
        label = df.loc[df["cluster"] == cluster_id, "cluster_label"].iloc[0]
        fg = folium.FeatureGroup(name=label, show=True)
        cluster_groups[cluster_id] = (fg, color)
        fmap.add_child(fg)

    valid = df.dropna(subset=["latitude", "longitude"])

    for _, row in valid.iterrows():
        cluster_id = int(row["cluster"])
        fg, color = cluster_groups[cluster_id]
        label = row.get("cluster_label", f"Cluster {cluster_id}")
        local_name = row.get("nome_local_votacao", "N/A")
        secao_id = row.get("secao_id", "N/A")

        popup_html = f"""
        <div style="font-family:monospace;font-size:12px;min-width:220px;">
            <b>📍 {local_name}</b><br/>
            <hr style="margin:4px 0;"/>
            <b>Seção:</b> {secao_id}<br/>
            <b>Bairro:</b> {row.get('bairro_local_votacao', 'N/A')}<br/>
            <b>Cluster:</b> {label}
        </div>
        """

        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=7,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=1.5,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{local_name} — {label}",
        ).add_to(fg)

    if focus_df is not None and candidate_name:
        _require_geo_columns(focus_df)
        _require_columns(
            focus_df,
            ["ano", "turno", "nome_candidato", "numero_candidato", "secao_id", "votos", "vote_share_pct"],
        )

        matched_name = _resolve_candidate_name(focus_df, candidate_name, ano=ano, turno=turno)
        metrics = build_candidate_focus_metrics(focus_df, ano=ano, turno=turno)
        section_focus = metrics["section_candidate"]
        municipality_candidate = metrics["municipality_candidate"]
        section_focus = section_focus[section_focus["nome_candidato"] == matched_name].copy()
        municipal_focus = municipality_candidate[
            municipality_candidate["nome_candidato"] == matched_name
        ]

        secao_focus_map: dict[str, dict] = {
            str(row.secao_id): {
                "is_green": bool(row.is_green),
                "votes": int(row.votos),
                "delta": float(row.delta_vs_municipal),
            }
            for row in section_focus.itertuples(index=False)
        }
        max_votes = float(section_focus["votos"].max()) if not section_focus.empty else 1.0

        fg_focus = folium.FeatureGroup(name=f"Foco candidato — {matched_name}", show=True)
        fmap.add_child(fg_focus)

        for _, row in valid.iterrows():
            secao_id = str(row.get("secao_id", ""))
            focus = secao_focus_map.get(secao_id)
            if not focus:
                continue
            intensity = max(0.15, min(float(focus["votes"]) / max_votes, 1.0)) if max_votes > 0 else 0.15
            color = _performance_color(bool(focus["is_green"]), intensity)
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=10.5 + (4.5 * intensity),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.28,
                weight=1.2,
                tooltip=(
                    f"Foco {matched_name} | Seção {secao_id} | "
                    f"{'forte' if bool(focus['is_green']) else 'perdendo'}"
                ),
            ).add_to(fg_focus)

        if not municipal_focus.empty:
            mrow = municipal_focus.iloc[0]
            focus_panel = f"""
            <div style="
                position: fixed; top: 62px; right: 12px; width: 300px;
                z-index: 9999; background: rgba(0,0,0,0.80); color:#f5f5f5;
                border:1px solid #555; border-radius:8px; padding:10px 12px;
                font-family:monospace; font-size:12px;">
                <b>Foco por candidato</b><br/>
                <span>{matched_name}</span>
                <hr style="border-color:#444; margin:8px 0;"/>
                <div>Média vote_share: <b>{float(mrow['avg_vote_share_pct']):.2f}%</b></div>
                <div>Média votos/seção: <b>{float(mrow['avg_votes_per_section']):.0f}</b></div>
                <div>% seções vencidas: <b>{float(mrow['win_sections_pct']):.2f}%</b></div>
                <div style="margin-top:6px; color:#86efac;">Verde: acima da média municipal</div>
                <div style="color:#fca5a5;">Vermelho: abaixo da média municipal</div>
            </div>
            """
            fmap.get_root().html.add_child(folium.Element(focus_panel))

    # Title overlay
    title_html = """
    <div style="
        position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
        background: rgba(0,0,0,0.75); color: #fff; padding: 10px 20px;
        border-radius: 8px; font-family: monospace; font-size: 14px;
        z-index: 9999; border: 1px solid #555;
    ">
        🧠 <b>Vesper Election Intel</b> | AI Cluster Map | Maricá/RJ
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title_html))
    folium.LayerControl(collapsed=False).add_to(fmap)

    out_path = output_path or (OUTPUTS_DIR / "cluster_map_marica.html")
    fmap.save(str(out_path))
    logger.success(f"Cluster map saved → {out_path}")
    return out_path


def generate_vote_explorer_map(
    df: pd.DataFrame,
    ano: int = 2024,
    turno: int = 1,
    output_path: Path | None = None,
) -> Path:
    """Generate a high-precision, filterable vote intelligence map."""
    _require_geo_columns(df)
    _require_columns(
        df,
        [
            "ano",
            "turno",
            "secao_id",
            "numero_zona",
            "nome_local_votacao",
            "bairro_local_votacao",
            "nome_candidato",
            "numero_candidato",
            "votos",
            "vote_share_pct",
            "latitude",
            "longitude",
        ],
    )

    subset = df[(df["ano"] == ano) & (df["turno"] == turno)].copy()
    if subset.empty:
        raise ValueError(f"No records found for ano={ano}, turno={turno}.")

    subset["nome_local_votacao"] = subset["nome_local_votacao"].astype(str).fillna("N/A")
    subset["bairro_local_votacao"] = subset["bairro_local_votacao"].astype(str).fillna("N/A")
    subset["nome_candidato"] = subset["nome_candidato"].astype(str).fillna("N/A")
    subset["numero_candidato"] = subset["numero_candidato"].astype(str).fillna("")
    subset["numero_zona"] = pd.to_numeric(subset["numero_zona"], errors="coerce").fillna(-1).astype(int)
    subset["votos"] = pd.to_numeric(subset["votos"], errors="coerce").fillna(0).astype(int)
    subset["vote_share_pct"] = pd.to_numeric(subset["vote_share_pct"], errors="coerce").fillna(0.0)

    metrics = build_candidate_focus_metrics(df, ano=ano, turno=turno)
    section_candidate = metrics["section_candidate"]
    district_candidate = metrics["district_candidate"]
    zone_candidate = metrics["zone_candidate"]
    municipality_candidate = metrics["municipality_candidate"].copy()

    city_benchmark = float(municipality_candidate["avg_vote_share_pct"].mean())
    municipality_candidate["city_benchmark_vote_share_pct"] = city_benchmark
    municipality_candidate["delta_vs_city_benchmark"] = (
        municipality_candidate["avg_vote_share_pct"] - municipality_candidate["city_benchmark_vote_share_pct"]
    )
    municipality_candidate["is_green"] = municipality_candidate["delta_vs_city_benchmark"] >= 0

    section_candidate = section_candidate.sort_values(
        ["secao_id", "votos"],
        ascending=[True, False],
    )

    # Candidate list for side panel
    candidate_totals = (
        subset.groupby(["nome_candidato", "numero_candidato"], as_index=False)["votos"]
        .sum()
        .sort_values(["nome_candidato", "votos"], ascending=[True, False])
    )
    candidate_totals = (
        candidate_totals
        .drop_duplicates(subset=["nome_candidato"], keep="first")
        .sort_values("votos", ascending=False)
    )

    fmap = _base_map()
    sections_payload: list[dict] = []
    for (secao_id, local, bairro, zona, lat, lon), chunk in section_candidate.groupby(
        [
            "secao_id",
            "nome_local_votacao",
            "bairro_local_votacao",
            "numero_zona",
            "latitude",
            "longitude",
        ],
        sort=False,
    ):
        candidate_rows = [
            {
                "candidate": str(row.nome_candidato),
                "votes": int(row.votos),
                "vote_share_pct": round(float(row.vote_share_pct), 4),
                "is_winner_section": bool(row.is_winner_section),
                "is_green": bool(row.is_green),
                "delta_vs_municipal": round(float(row.delta_vs_municipal), 4),
                "municipal_avg_vote_share_pct": round(float(row.municipal_avg_vote_share_pct), 4),
            }
            for row in chunk.itertuples(index=False)
        ]
        sections_payload.append(
            {
                "secao_id": str(secao_id),
                "school": str(local),
                "district": str(bairro),
                "zone": int(zona),
                "lat": float(lat),
                "lon": float(lon),
                "total_votes": int(chunk["votos"].sum()),
                "candidates": candidate_rows,
            }
        )

    candidate_options = [
        {
            "name": str(row.nome_candidato),
            "number": str(row.numero_candidato),
            "votes": int(row.votos),
        }
        for row in candidate_totals.itertuples(index=False)
    ]

    district_payload = [
        {
            "region": str(row.bairro_local_votacao),
            "candidate": str(row.nome_candidato),
            "lat": float(row.latitude),
            "lon": float(row.longitude),
            "avg_vote_share_pct": round(float(row.avg_vote_share_pct), 4),
            "avg_votes_per_section": round(float(row.avg_votes_per_section), 4),
            "win_sections_pct": round(float(row.win_sections_pct), 4),
            "total_votes": int(row.total_votes),
            "total_sections": int(row.total_sections),
            "delta_vs_municipal": round(float(row.delta_vs_municipal), 4),
            "is_green": bool(row.is_green),
        }
        for row in district_candidate.itertuples(index=False)
        if pd.notna(row.latitude) and pd.notna(row.longitude)
    ]

    zone_payload = [
        {
            "region": f"Zona {int(row.numero_zona)}",
            "zone": int(row.numero_zona),
            "candidate": str(row.nome_candidato),
            "lat": float(row.latitude),
            "lon": float(row.longitude),
            "avg_vote_share_pct": round(float(row.avg_vote_share_pct), 4),
            "avg_votes_per_section": round(float(row.avg_votes_per_section), 4),
            "win_sections_pct": round(float(row.win_sections_pct), 4),
            "total_votes": int(row.total_votes),
            "total_sections": int(row.total_sections),
            "delta_vs_municipal": round(float(row.delta_vs_municipal), 4),
            "is_green": bool(row.is_green),
        }
        for row in zone_candidate.itertuples(index=False)
        if int(row.numero_zona) >= 0 and pd.notna(row.latitude) and pd.notna(row.longitude)
    ]

    municipality_payload = [
        {
            "region": TARGET_CONFIG.municipio_nome,
            "candidate": str(row.nome_candidato),
            "lat": float(TARGET_CONFIG.fallback_lat),
            "lon": float(TARGET_CONFIG.fallback_lon),
            "avg_vote_share_pct": round(float(row.avg_vote_share_pct), 4),
            "avg_votes_per_section": round(float(row.avg_votes_per_section), 4),
            "win_sections_pct": round(float(row.win_sections_pct), 4),
            "total_votes": int(row.total_votes),
            "total_sections": int(row.total_sections),
            "city_benchmark_vote_share_pct": round(float(row.city_benchmark_vote_share_pct), 4),
            "delta_vs_city_benchmark": round(float(row.delta_vs_city_benchmark), 4),
            "is_green": bool(row.is_green),
        }
        for row in municipality_candidate.itertuples(index=False)
    ]

    valid_geo_subset = subset.dropna(subset=["latitude", "longitude"])
    if valid_geo_subset.empty:
        municipality_shape = {
            "polygon": [],
        }
    else:
        min_lat = float(valid_geo_subset["latitude"].min())
        max_lat = float(valid_geo_subset["latitude"].max())
        min_lon = float(valid_geo_subset["longitude"].min())
        max_lon = float(valid_geo_subset["longitude"].max())
        municipality_shape = {
            "polygon": [
                [min_lat, min_lon],
                [min_lat, max_lon],
                [max_lat, max_lon],
                [max_lat, min_lon],
            ],
        }

    sections_json = json.dumps(sections_payload, ensure_ascii=False)
    districts_json = json.dumps(district_payload, ensure_ascii=False)
    zones_json = json.dumps(zone_payload, ensure_ascii=False)
    municipality_json = json.dumps(municipality_payload, ensure_ascii=False)
    municipality_shape_json = json.dumps(municipality_shape, ensure_ascii=False)
    candidates_json = json.dumps(candidate_options, ensure_ascii=False)
    map_var = fmap.get_name()

    control_panel = """
    <div id="vesper-vote-controls" style="
        position: fixed; top: 70px; left: 12px; width: 380px; max-height: 78vh;
        overflow:auto; z-index:9999; background: rgba(0,0,0,0.82); color:#fff;
        border:1px solid #555; border-radius:8px; padding:10px 12px;
        font-family:monospace; font-size:12px;">
        <div style="font-size:13px; margin-bottom:8px;">
            <b>Filtros Inteligentes</b>
        </div>
        <label for="candidate-filter"><b>Candidato (nome ou número)</b></label><br/>
         <input id="candidate-filter" type="text" list="candidate-suggestions"
             placeholder="Ex.: 13, cláudio, freixo..."
               style="width:100%; margin:4px 0 8px 0; padding:5px;" />
         <datalist id="candidate-suggestions"></datalist>
        <label for="school-filter"><b>Colégio / Local</b></label><br/>
        <input id="school-filter" type="text" placeholder="Digite parte do nome do colégio..."
               style="width:100%; margin:4px 0 8px 0; padding:5px;" />
        <button id="clear-filters" style="width:100%; padding:6px; cursor:pointer;">
            Limpar filtros
        </button>
        <hr style="margin:10px 0; border-color:#555;"/>
        <div id="candidate-summary" style="background:rgba(255,255,255,0.06); border:1px solid #444; border-radius:6px; padding:8px; margin-bottom:10px; color:#d4d4d4;">
            Selecione um candidato para ativar as camadas verde/vermelho.
        </div>
        <div id="filter-summary" style="color:#ddd; margin-bottom:8px;">Carregando...</div>
        <div id="candidate-list" style="max-height:38vh; overflow:auto; border-top:1px solid #444; padding-top:8px;"></div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(control_panel))

    # Candidate side panel
    title_html = f"""
    <div style="
        position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
        background: rgba(0,0,0,0.75); color: #fff; padding: 10px 20px;
        border-radius: 8px; font-family: monospace; font-size: 14px;
        z-index: 9999; border: 1px solid #555;">
        🔎 <b>Vesper Election Intel</b> | Votos por colégio com filtros avançados | {ano} T{turno}
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title_html))

    js_code = f"""
    <script>
    (function() {{
        const sections = {sections_json};
        const districtStats = {districts_json};
        const zoneStats = {zones_json};
        const municipalityStats = {municipality_json};
        const municipalityShape = {municipality_shape_json};
        const candidates = {candidates_json};
        const candidateFilter = document.getElementById("candidate-filter");
        const candidateSummary = document.getElementById("candidate-summary");
        const candidateSuggestions = document.getElementById("candidate-suggestions");
        const schoolFilter = document.getElementById("school-filter");
        const clearBtn = document.getElementById("clear-filters");
        const summary = document.getElementById("filter-summary");
        const candidateList = document.getElementById("candidate-list");
        let map = null;
        let markersLayer = null;

        const candidateByName = new Map();
        const candidateByNumber = new Map();
        const municipalByCandidate = new Map();

        candidates.forEach((c) => {{
            const nameKey = c.name.toLowerCase();
            candidateByName.set(nameKey, c);
            if (c.number) {{
                candidateByNumber.set(String(c.number).toLowerCase(), c);
            }}
        }});
        municipalityStats.forEach((row) => municipalByCandidate.set(row.candidate.toLowerCase(), row));

        function formatNumber(n) {{
            return n.toLocaleString("pt-BR");
        }}

        function formatPct(n) {{
            return Number(n || 0).toLocaleString("pt-BR", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}) + "%";
        }}

        function escapeHtml(text) {{
            const div = document.createElement("div");
            div.innerText = text;
            return div.innerHTML;
        }}

        function clamp(value, min, max) {{
            return Math.max(min, Math.min(max, value));
        }}

        function performanceColor(isGreen, intensity) {{
            const t = clamp(intensity, 0, 1);
            const hue = isGreen ? 120 : 0;
            const saturation = isGreen ? 72 : 80;
            const lightness = 86 - (42 * t);
            return `hsl(${{hue}} ${{saturation}}% ${{lightness}}%)`;
        }}

        function resolveCandidate(term) {{
            const clean = term.trim().toLowerCase();
            if (!clean) return null;
            if (candidateByName.has(clean)) return candidateByName.get(clean);
            if (candidateByNumber.has(clean)) return candidateByNumber.get(clean);

            const partial = candidates.filter((c) =>
                c.name.toLowerCase().includes(clean) || String(c.number || "").toLowerCase().includes(clean)
            );
            return partial.length === 1 ? partial[0] : null;
        }}

        function sectionCandidateEntry(section, candidateName) {{
            return section.candidates.find((c) => c.candidate.toLowerCase() === candidateName.toLowerCase()) || null;
        }}

        function sectionMatches(section, candidateTerm, schoolTerm) {{
            const schoolMatch = !schoolTerm
                || section.school.toLowerCase().includes(schoolTerm)
                || section.district.toLowerCase().includes(schoolTerm)
                || section.secao_id.toLowerCase().includes(schoolTerm)
                || String(section.zone).includes(schoolTerm);
            if (!schoolMatch) return false;

            if (!candidateTerm) return true;
            return section.candidates.some((c) => c.candidate.toLowerCase().includes(candidateTerm));
        }}

        function buildCandidateList() {{
            const previewSize = 80;
            candidateList.innerHTML = "<b>Candidatos disponíveis: " + candidates.length + "</b><br/>"
                + "<span style='color:#bbb'>Mostrando top " + previewSize + " por votos</span><br/><br/>";

            candidateSuggestions.innerHTML = "";

            candidates.slice(0, previewSize).forEach((c, idx) => {{
                const item = document.createElement("div");
                item.style.marginBottom = "4px";
                item.style.cursor = "pointer";
                const numberLabel = c.number ? " (#" + escapeHtml(String(c.number)) + ")" : "";
                item.innerHTML = (idx + 1) + ". " + escapeHtml(c.name) + numberLabel + " - <b>" + formatNumber(c.votes) + "</b>";
                item.addEventListener("click", () => {{
                    candidateFilter.value = c.name;
                    render();
                }});
                candidateList.appendChild(item);

                const option = document.createElement("option");
                option.value = c.name;
                option.label = c.number ? c.name + " (#" + c.number + ")" : c.name;
                candidateSuggestions.appendChild(option);
            }});
        }}

        function popupHtml(section, candidateTerm) {{
            let rows = section.candidates;
            if (candidateTerm) {{
                rows = rows.filter((r) => r.candidate.toLowerCase().includes(candidateTerm));
            }}
            if (rows.length === 0) {{
                rows = section.candidates.slice(0, 10);
            }} else if (!candidateTerm) {{
                rows = rows.slice(0, 15);
            }}
            const bodyRows = rows.map((r) =>
                "<tr><td>" + escapeHtml(r.candidate) + "</td><td style='text-align:right;'>" + formatNumber(r.votes) + "</td></tr>"
            ).join("");
            const viewHint = candidateTerm
                ? "Filtro de candidato ativo"
                : "Mostrando top 15 candidatos nesta seção";
            return `
                <div style="font-family:monospace;font-size:12px;min-width:330px;max-height:280px;overflow:auto;">
                    <b>${{escapeHtml(section.school)}}</b><br/>
                    <b>Seção:</b> ${{escapeHtml(section.secao_id)}}<br/>
                    <b>Bairro:</b> ${{escapeHtml(section.district)}} | <b>Zona:</b> ${{escapeHtml(String(section.zone))}}<br/>
                    <b>Total na seção:</b> ${{formatNumber(section.total_votes)}}
                    <br/><span style="color:#bbb;">${{viewHint}}</span>
                    <hr style="margin:6px 0;"/>
                    <b>Votos por candidato</b>
                    <table style="width:100%;border-collapse:collapse;">
                        <thead><tr><th style="text-align:left;">Candidato</th><th style="text-align:right;">Votos</th></tr></thead>
                        <tbody>${{bodyRows}}</tbody>
                    </table>
                </div>
            `;
        }}

        function updateCandidateSummary(selectedCandidate, layerRows, layerName) {{
            if (!selectedCandidate) {{
                candidateSummary.innerHTML = "Selecione um candidato para ativar as camadas verde/vermelho.";
                return;
            }}
            const municipal = municipalByCandidate.get(selectedCandidate.name.toLowerCase());
            if (!municipal) {{
                candidateSummary.innerHTML = "Sem métricas para o candidato selecionado.";
                return;
            }}

            let greenCount = 0;
            let redCount = 0;
            layerRows.forEach((row) => {{
                if (row.is_green) greenCount += 1;
                else redCount += 1;
            }});

            candidateSummary.innerHTML = `
                <div><b>Foco:</b> ${{escapeHtml(selectedCandidate.name)}}</div>
                <div style="margin-top:4px;"><b>Media vote_share:</b> ${{formatPct(municipal.avg_vote_share_pct)}}</div>
                <div><b>Media votos/seção:</b> ${{formatNumber(Math.round(municipal.avg_votes_per_section || 0))}}</div>
                <div><b>% seções vencidas:</b> ${{formatPct(municipal.win_sections_pct)}}</div>
                <div><b>Camada ativa:</b> ${{escapeHtml(layerName)}} | <span style="color:#86efac">Verde: ${{greenCount}}</span> | <span style="color:#fca5a5">Vermelho: ${{redCount}}</span></div>
            `;
        }}

        function chooseMacroLayer(zoom) {{
            const hasZones = zoneStats.length > 0;
            if (zoom < 11) return "municipality";
            if (zoom < 13 && hasZones) return "zone";
            if (zoom < 14) return "district";
            return "section";
        }}

        function render() {{
            if (!map || !markersLayer) return;
            const candidateTerm = candidateFilter.value.trim().toLowerCase();
            const schoolTerm = schoolFilter.value.trim().toLowerCase();
            const selectedCandidate = resolveCandidate(candidateFilter.value);
            const zoom = map.getZoom();
            const activeLayer = chooseMacroLayer(zoom);

            markersLayer.clearLayers();

            const visibleSections = sections.filter((s) => sectionMatches(s, candidateTerm, schoolTerm));

            if (activeLayer === "section") {{
                let maxSelectedVotes = 1;
                if (selectedCandidate) {{
                    visibleSections.forEach((s) => {{
                        const entry = sectionCandidateEntry(s, selectedCandidate.name);
                        if (entry && entry.votes > maxSelectedVotes) maxSelectedVotes = entry.votes;
                    }});
                }}

                visibleSections.forEach((s) => {{
                    let markerColor = "#00d5ff";
                    let fillOpacity = 0.78;
                    let radius = 7;

                    if (selectedCandidate) {{
                        const entry = sectionCandidateEntry(s, selectedCandidate.name);
                        if (entry) {{
                            const intensity = clamp(entry.votes / maxSelectedVotes, 0.1, 1);
                            markerColor = performanceColor(entry.is_green, intensity);
                            fillOpacity = 0.88;
                            radius = 7 + (3 * intensity);
                        }} else {{
                            markerColor = "#475569";
                            fillOpacity = 0.45;
                        }}
                    }}

                    const marker = L.circleMarker([s.lat, s.lon], {{
                        radius,
                        color: markerColor,
                        fillColor: markerColor,
                        fillOpacity,
                        weight: 1.3
                    }});
                    marker.bindPopup(popupHtml(s, candidateTerm), {{ maxWidth: 450 }});
                    marker.bindTooltip(`${{s.school}} | Seção ${{s.secao_id}} | Total: ${{formatNumber(s.total_votes)}}`);
                    marker.addTo(markersLayer);
                }});

                updateCandidateSummary(selectedCandidate, visibleSections
                    .map((s) => sectionCandidateEntry(s, selectedCandidate ? selectedCandidate.name : ""))
                    .filter((row) => row), "Seções");

                summary.innerHTML = "Camada: <b>Seções</b> | Locais visíveis: <b>" + formatNumber(visibleSections.length) + "</b>";
                return;
            }}

            if (!selectedCandidate) {{
                summary.innerHTML = "Selecione um candidato para visualizar as regiões verde/vermelho nas camadas macro.";
                candidateSummary.innerHTML = "Selecione um candidato para ativar as camadas verde/vermelho.";
                return;
            }}

            let macroRows = [];
            let layerLabel = "Município";
            if (activeLayer === "district") {{
                macroRows = districtStats.filter((row) =>
                    row.candidate.toLowerCase() === selectedCandidate.name.toLowerCase()
                    && (!schoolTerm || row.region.toLowerCase().includes(schoolTerm))
                );
                layerLabel = "Bairros";
            }} else if (activeLayer === "zone") {{
                macroRows = zoneStats.filter((row) =>
                    row.candidate.toLowerCase() === selectedCandidate.name.toLowerCase()
                    && (!schoolTerm || row.region.toLowerCase().includes(schoolTerm) || String(row.zone).includes(schoolTerm))
                );
                layerLabel = "Zonas";
            }} else {{
                macroRows = municipalityStats.filter((row) => row.candidate.toLowerCase() === selectedCandidate.name.toLowerCase());
                layerLabel = "Município";
            }}

            const maxDelta = Math.max(1, ...macroRows.map((row) => Math.abs(row.delta_vs_municipal || row.delta_vs_city_benchmark || 0)));

            macroRows.forEach((row) => {{
                const delta = row.delta_vs_municipal !== undefined ? row.delta_vs_municipal : row.delta_vs_city_benchmark;
                const intensity = clamp(Math.abs(delta) / maxDelta, 0.15, 1);
                const color = performanceColor(Boolean(row.is_green), intensity);

                if (activeLayer === "municipality" && municipalityShape.polygon && municipalityShape.polygon.length >= 3) {{
                    const polygon = L.polygon(municipalityShape.polygon, {{
                        color,
                        fillColor: color,
                        fillOpacity: 0.24,
                        weight: 2.0,
                    }});
                    polygon.bindPopup(`
                        <div style="font-family:monospace;font-size:12px;min-width:280px;">
                            <b>${{escapeHtml(row.region)}}</b><br/>
                            <b>Candidato:</b> ${{escapeHtml(selectedCandidate.name)}}<br/>
                            <b>Media vote_share:</b> ${{formatPct(row.avg_vote_share_pct)}}<br/>
                            <b>Media votos/seção:</b> ${{formatNumber(Math.round(row.avg_votes_per_section || 0))}}<br/>
                            <b>% seções vencidas:</b> ${{formatPct(row.win_sections_pct)}}<br/>
                            <b>Total de votos:</b> ${{formatNumber(row.total_votes || 0)}}<br/>
                        </div>
                    `, {{ maxWidth: 360 }});
                    polygon.bindTooltip(`${{row.region}} | ${{selectedCandidate.name}} | ${{row.is_green ? "forte" : "perdendo"}}`);
                    polygon.addTo(markersLayer);
                    return;
                }}

                const radius = 14 + (10 * intensity);
                const marker = L.circleMarker([row.lat, row.lon], {{
                    radius,
                    color,
                    fillColor: color,
                    fillOpacity: 0.72,
                    weight: 1.2,
                }});
                marker.bindPopup(`
                    <div style="font-family:monospace;font-size:12px;min-width:280px;">
                        <b>${{escapeHtml(row.region)}}</b><br/>
                        <b>Candidato:</b> ${{escapeHtml(selectedCandidate.name)}}<br/>
                        <b>Media vote_share:</b> ${{formatPct(row.avg_vote_share_pct)}}<br/>
                        <b>Media votos/seção:</b> ${{formatNumber(Math.round(row.avg_votes_per_section || 0))}}<br/>
                        <b>% seções vencidas:</b> ${{formatPct(row.win_sections_pct)}}<br/>
                        <b>Total de votos:</b> ${{formatNumber(row.total_votes || 0)}}<br/>
                    </div>
                `, {{ maxWidth: 360 }});
                marker.bindTooltip(`${{row.region}} | ${{selectedCandidate.name}} | ${{row.is_green ? "forte" : "perdendo"}}`);
                marker.addTo(markersLayer);
            }});

            updateCandidateSummary(selectedCandidate, macroRows, layerLabel);

            summary.innerHTML = "Camada: <b>" + layerLabel + "</b> | Regiões visíveis: <b>" + formatNumber(macroRows.length) + "</b>";
        }}

        candidateFilter.addEventListener("input", render);
        schoolFilter.addEventListener("input", render);
        candidateFilter.addEventListener("change", render);
        clearBtn.addEventListener("click", () => {{
            candidateFilter.value = "";
            schoolFilter.value = "";
            render();
        }});

        function initWhenMapReady() {{
            const maybeMap = window["{map_var}"];
            if (!maybeMap) {{
                setTimeout(initWhenMapReady, 50);
                return;
            }}
            map = maybeMap;
            markersLayer = L.layerGroup().addTo(map);
            buildCandidateList();
            map.on("zoomend", render);
            render();
        }}

        initWhenMapReady();
    }})();
    </script>
    """
    fmap.get_root().html.add_child(folium.Element(js_code))

    out_path = output_path or (OUTPUTS_DIR / f"vote_explorer_{ano}_T{turno}.html")
    fmap.save(str(out_path))
    logger.success(f"Vote explorer map saved → {out_path}")
    return out_path


def generate_intel_report(
    df: pd.DataFrame,
    labeled_df: pd.DataFrame,
    candidate_name: str,
    ano: int = 2024,
    turno: int = 1,
    output_path: Path | None = None,
) -> Path:
    """
    Generate the unified Vesper Intel Report.

    Merges heatmap, AI cluster markers, KPI sidebar, and per-section
    candidate breakdowns into a single self-contained HTML file.

    Parameters
    ----------
    df : pd.DataFrame
        Geocoded, processed election DataFrame (all candidates / years).
    labeled_df : pd.DataFrame
        Output of run_kmeans() — pivot with 'cluster', 'cluster_label', 'secao_id'.
    candidate_name : str
        Primary candidate for heatmap and KPI focus (name or number).
    ano : int
        Election year. Default: 2024.
    turno : int
        Election round. Default: 1.
    output_path : Path, optional
        Output HTML path. Auto-generated if None.

    Returns
    -------
    Path
        Absolute path to the saved HTML report.
    """
    _require_geo_columns(df)
    _require_columns(df, [
        "ano", "turno", "secao_id", "nome_local_votacao", "bairro_local_votacao",
        "nome_candidato", "numero_candidato", "votos", "vote_share_pct",
        "numero_zona", "latitude", "longitude",
    ])
    _require_columns(labeled_df, ["secao_id", "cluster", "cluster_label"])

    matched_name = _resolve_candidate_name(df, candidate_name, ano=ano, turno=turno)
    logger.info(f"Generating Intel Report | Candidate: '{matched_name}' | {ano} T{turno}")

    # ── Metrics ────────────────────────────────────────────────────────────
    metrics = build_candidate_focus_metrics(df, ano=ano, turno=turno)
    section_candidate = metrics["section_candidate"].sort_values(
        ["secao_id", "votos"], ascending=[True, False]
    )
    municipality_candidate = metrics["municipality_candidate"].copy()
    city_bm = float(municipality_candidate["avg_vote_share_pct"].mean())
    municipality_candidate["city_benchmark_vote_share_pct"] = city_bm
    municipality_candidate["delta_vs_city_benchmark"] = (
        municipality_candidate["avg_vote_share_pct"] - city_bm
    )
    municipality_candidate["is_green"] = municipality_candidate["delta_vs_city_benchmark"] >= 0

    subset = df[(df["ano"] == ano) & (df["turno"] == turno)].copy()
    for col in ("nome_local_votacao", "bairro_local_votacao", "nome_candidato"):
        subset[col] = subset[col].astype(str).fillna("N/A")
    subset["numero_candidato"] = subset["numero_candidato"].astype(str).fillna("")
    subset["numero_zona"] = pd.to_numeric(subset["numero_zona"], errors="coerce").fillna(-1).astype(int)
    subset["votos"] = pd.to_numeric(subset["votos"], errors="coerce").fillna(0).astype(int)
    subset["vote_share_pct"] = pd.to_numeric(subset["vote_share_pct"], errors="coerce").fillna(0.0)

    # ── Cluster map {secao_id → {cluster_id, label, color}} ────────────────
    cid_to_color: dict[int, str] = {
        int(cid): _CYBER_CLUSTER_COLORS[int(cid) % len(_CYBER_CLUSTER_COLORS)]
        for cid in sorted(labeled_df["cluster"].unique())
    }
    secao_cluster: dict[str, dict] = {
        str(row.secao_id): {
            "cluster_id": int(row.cluster),
            "label": str(row.cluster_label),
            "color": cid_to_color[int(row.cluster)],
        }
        for row in labeled_df.itertuples(index=False)
    }
    cluster_legend_list = [
        {
            "id": cid,
            "label": labeled_df.loc[labeled_df["cluster"] == cid, "cluster_label"].iloc[0],
            "color": color,
        }
        for cid, color in sorted(cid_to_color.items())
    ]

    # ── Sections payload ────────────────────────────────────────────────────
    sections_payload: list[dict] = []
    for (secao_id, local, bairro, zona, lat, lon), chunk in section_candidate.groupby(
        ["secao_id", "nome_local_votacao", "bairro_local_votacao",
         "numero_zona", "latitude", "longitude"],
        sort=False,
    ):
        sections_payload.append({
            "secao_id": str(secao_id),
            "school": str(local),
            "district": str(bairro),
            "zone": int(zona),
            "lat": float(lat),
            "lon": float(lon),
            "total_votes": int(chunk["votos"].sum()),
            "candidates": [
                {
                    "candidate": str(r.nome_candidato),
                    "votes": int(r.votos),
                    "vote_share_pct": round(float(r.vote_share_pct), 4),
                    "is_winner_section": bool(r.is_winner_section),
                    "is_green": bool(r.is_green),
                    "delta_vs_municipal": round(float(r.delta_vs_municipal), 4),
                }
                for r in chunk.itertuples(index=False)
            ],
        })

    # ── Heatmap data for primary candidate ─────────────────────────────────
    cand_rows = section_candidate[section_candidate["nome_candidato"] == matched_name]
    heat_data_list = [
        [float(r.latitude), float(r.longitude), int(r.votos)]
        for r in cand_rows.itertuples(index=False)
        if not (pd.isna(r.latitude) or pd.isna(r.longitude)) and r.votos > 0
    ]
    muni_focus = municipality_candidate[municipality_candidate["nome_candidato"] == matched_name]
    total_votes_primary = int(muni_focus["total_votes"].iloc[0]) if not muni_focus.empty else 0

    # ── Municipality + candidate option payloads ────────────────────────────
    municipality_payload = [
        {
            "candidate": str(r.nome_candidato),
            "avg_vote_share_pct": round(float(r.avg_vote_share_pct), 4),
            "avg_votes_per_section": round(float(r.avg_votes_per_section), 4),
            "win_sections_pct": round(float(r.win_sections_pct), 4),
            "total_votes": int(r.total_votes),
            "sections_won": int(r.sections_won),
            "total_sections": int(r.total_sections),
            "is_green": bool(r.is_green),
        }
        for r in municipality_candidate.itertuples(index=False)
    ]
    candidate_totals = (
        subset.groupby(["nome_candidato", "numero_candidato"], as_index=False)["votos"]
        .sum()
        .drop_duplicates(subset=["nome_candidato"], keep="first")
        .sort_values("votos", ascending=False)
    )
    candidate_options = [
        {"name": str(r.nome_candidato), "number": str(r.numero_candidato), "votes": int(r.votos)}
        for r in candidate_totals.itertuples(index=False)
    ]

    # ── Serialize ───────────────────────────────────────────────────────────
    sections_json      = json.dumps(sections_payload,    ensure_ascii=False)
    cluster_map_json   = json.dumps(secao_cluster,       ensure_ascii=False)
    cluster_legend_json = json.dumps(cluster_legend_list, ensure_ascii=False)
    municipality_json  = json.dumps(municipality_payload, ensure_ascii=False)
    candidates_json    = json.dumps(candidate_options,   ensure_ascii=False)
    heat_payload_json  = json.dumps(
        {"data": heat_data_list, "candidate": matched_name, "total_votes": total_votes_primary},
        ensure_ascii=False,
    )

    # ── Build Folium base map ────────────────────────────────────────────────
    fmap = _base_map()
    map_var = fmap.get_name()

    # Inject Leaflet.heat plugin inline (no CDN dependency)
    fmap.get_root().header.add_child(folium.Element(
        f"<script>{_LEAFLET_HEAT_JS}</script>"
    ))
    # Inject custom CSS
    fmap.get_root().header.add_child(folium.Element(_CYBER_REPORT_CSS))

    # ── Sidebar HTML ─────────────────────────────────────────────────────────
    sidebar_html = f"""
<div id="vesper-sidebar">
  <div class="sb-head">
    <div class="sb-logo">▸ VESPER INTEL SYSTEM</div>
    <div class="sb-title">🗳️ Election Intel Report</div>
    <div class="sb-sub">MARICÁ / RJ · {ano} · TURNO {turno}</div>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Indicadores</div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-lbl">Votos Totais</div>
        <div class="kpi-val" id="kpi-votes">—</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">% Seções Ganhas</div>
        <div class="kpi-val am" id="kpi-dom">—</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">Seções</div>
        <div class="kpi-val el" id="kpi-sec">—</div>
      </div>
    </div>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Filtrar Candidato</div>
    <input id="cfi" type="text" list="cfi-dl" placeholder="Nome ou número...">
    <datalist id="cfi-dl"></datalist>
    <button id="intel-clear">✕ LIMPAR</button>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Estatísticas</div>
    <div id="intel-stats">Selecione um candidato.</div>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Clusters IA</div>
    <div id="intel-clegend"></div>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Camadas do Mapa</div>
    <label class="lyr"><input type="checkbox" id="tog-heat" checked><span>🔥 Heatmap de Votos</span></label>
    <label class="lyr"><input type="checkbox" id="tog-mrk" checked><span>📍 Locais de Votação</span></label>
  </div>

  <div class="sb-sec">
    <div class="sb-label">▸ Top Candidatos</div>
    <div id="intel-clist"></div>
  </div>
</div>
"""
    fmap.get_root().html.add_child(folium.Element(sidebar_html))

    # ── Main JS ──────────────────────────────────────────────────────────────
    js_code = f"""
<script>
(function() {{
  const sections       = {sections_json};
  const clusterMap     = {cluster_map_json};
  const clusterLegend  = {cluster_legend_json};
  const munStats       = {municipality_json};
  const candidates     = {candidates_json};
  const heatPayload    = {heat_payload_json};

  let map = null, heatLayer = null, markersLayer = null;

  const byName   = new Map();
  const byNumber = new Map();
  const byMun    = new Map();
  candidates.forEach(c => {{
    byName.set(c.name.toLowerCase(), c);
    if (c.number) byNumber.set(String(c.number).toLowerCase(), c);
  }});
  munStats.forEach(r => byMun.set(r.candidate.toLowerCase(), r));

  function fmt(n)    {{ return Number(n||0).toLocaleString("pt-BR"); }}
  function pct(n)    {{ return Number(n||0).toLocaleString("pt-BR",{{minimumFractionDigits:1,maximumFractionDigits:1}})+"%"; }}
  function esc(t)    {{ const d=document.createElement("div"); d.innerText=String(t); return d.innerHTML; }}
  function clamp(v,a,b) {{ return Math.max(a,Math.min(b,v)); }}

  function resolveC(term) {{
    const t = term.trim().toLowerCase();
    if (!t) return null;
    if (byName.has(t)) return byName.get(t);
    if (byNumber.has(t)) return byNumber.get(t);
    const partial = candidates.filter(c => c.name.toLowerCase().includes(t) || String(c.number||"").includes(t));
    return partial.length === 1 ? partial[0] : null;
  }}

  function perfColor(green, intensity) {{
    const t = clamp(intensity, 0, 1);
    return `hsl(${{green?120:0}} ${{green?72:80}}% ${{86-42*t}}%)`;
  }}

  function populateLegend() {{
    const el = document.getElementById("intel-clegend");
    clusterLegend.forEach(c => {{
      const d = document.createElement("div");
      d.className = "ci";
      d.innerHTML = `<span class="cd" style="background:${{esc(c.color)}}"></span><span>${{esc(c.label)}}</span>`;
      el.appendChild(d);
    }});
  }}

  function populateCandList() {{
    const el = document.getElementById("intel-clist");
    const dl = document.getElementById("cfi-dl");
    candidates.slice(0,60).forEach((c,i) => {{
      const d = document.createElement("div");
      d.className = "ci-row";
      d.innerHTML = `<span style="color:#555">${{i+1}}.</span> ${{esc(c.name)}}${{c.number?` <span style="color:#555">#${{esc(c.number)}}</span>`:""}} <b style="color:#e8e8e8">${{fmt(c.votes)}}</b>`;
      d.addEventListener("click", () => {{ document.getElementById("cfi").value = c.name; onChange(); }});
      el.appendChild(d);
      const o = document.createElement("option"); o.value = c.name; dl.appendChild(o);
    }});
  }}

  function updateKpis(name) {{
    const m = name ? byMun.get(name.toLowerCase()) : null;
    document.getElementById("kpi-votes").textContent = m ? fmt(m.total_votes) : "—";
    document.getElementById("kpi-dom").textContent   = m ? pct(m.win_sections_pct) : "—";
    document.getElementById("kpi-sec").textContent   = m ? fmt(m.sections_won)+"/"+fmt(m.total_sections) : "—";
  }}

  function updateStats(name) {{
    const el = document.getElementById("intel-stats");
    if (!name) {{ el.innerHTML = "Selecione um candidato."; return; }}
    const m = byMun.get(name.toLowerCase());
    if (!m) {{ el.innerHTML = "Sem dados."; return; }}
    const cls = m.is_green ? "sp" : "sn";
    const arrow = m.is_green ? "▲" : "▼";
    el.innerHTML = `
      <div class="sr">Total: <span class="sv">${{fmt(m.total_votes)}} votos</span></div>
      <div class="sr">Média/seção: <span class="sv">${{fmt(Math.round(m.avg_votes_per_section||0))}}</span></div>
      <div class="sr">Vote share médio: <span class="sv">${{pct(m.avg_vote_share_pct)}}</span></div>
      <div class="sr">Seções vencidas: <span class="sv">${{fmt(m.sections_won)}} (${{pct(m.win_sections_pct)}})</span></div>
      <div class="sr">Status: <span class="${{cls}}">${{arrow}} ${{m.is_green?"ACIMA DA MÉDIA":"ABAIXO DA MÉDIA"}}</span></div>
    `;
  }}

  function popupHtml(section, candidateTerm) {{
    let rows = section.candidates.slice();
    if (candidateTerm) {{
      const f = rows.filter(r => r.candidate.toLowerCase().includes(candidateTerm));
      if (f.length) rows = f;
    }}
    rows = rows.slice(0,15);
    const ci = clusterMap[section.secao_id];
    const badge = ci ? `<span style="background:${{esc(ci.color)}};color:#000;border-radius:3px;padding:1px 6px;font-size:10px;">${{esc(ci.label)}}</span>` : "";
    const bodyRows = rows.map(r => {{
      const s = r.is_winner_section ? " style='color:#39ff14'" : "";
      return `<tr><td${{s}}>${{esc(r.candidate)}}</td><td style="text-align:right">${{fmt(r.votes)}}</td><td style="text-align:right;color:#666">${{pct(r.vote_share_pct)}}</td></tr>`;
    }}).join("");
    return `<div style="font-family:'Courier New',monospace;font-size:11px;min-width:380px;max-height:320px;overflow:auto;background:#0a0a0a;color:#e8e8e8;border-radius:7px;padding:12px;">
      <b style="font-size:13px;color:#fff">${{esc(section.school)}}</b><br/>
      <span style="color:#666">${{esc(section.district)}} · Zona ${{esc(String(section.zone))}} · ${{esc(section.secao_id)}}</span>
      <div style="margin:5px 0">${{badge}}</div>
      <div style="color:#ffb300;margin-bottom:8px">Total na seção: <b>${{fmt(section.total_votes)}}</b> votos</div>
      <hr style="border-color:#222;margin:6px 0"/>
      <table style="width:100%;border-collapse:collapse;">
        <thead><tr style="color:#666;font-size:10px;border-bottom:1px solid #222">
          <th style="text-align:left;padding-bottom:4px;font-weight:normal">Candidato</th>
          <th style="text-align:right;padding-bottom:4px;font-weight:normal">Votos</th>
          <th style="text-align:right;padding-bottom:4px;font-weight:normal">Share</th>
        </tr></thead>
        <tbody>${{bodyRows}}</tbody>
      </table>
    </div>`;
  }}

  function renderMarkers(selected) {{
    markersLayer.clearLayers();
    const term = document.getElementById("cfi").value.trim().toLowerCase();
    let maxV = 1;
    if (selected) {{
      sections.forEach(s => {{
        const e = s.candidates.find(c => c.candidate.toLowerCase() === selected.name.toLowerCase());
        if (e && e.votes > maxV) maxV = e.votes;
      }});
    }}
    sections.forEach(s => {{
      let color = (clusterMap[s.secao_id]||{{}}).color || "#607080";
      let radius = 7, fillOp = 0.78;
      if (selected) {{
        const e = s.candidates.find(c => c.candidate.toLowerCase() === selected.name.toLowerCase());
        if (e) {{
          const intensity = clamp(e.votes / maxV, 0.12, 1);
          color = perfColor(e.is_green, intensity);
          radius = 6 + (5 * intensity);
          fillOp = 0.88;
        }} else {{
          color = "#1e1e1e"; fillOp = 0.4; radius = 5;
        }}
      }}
      const m = L.circleMarker([s.lat, s.lon], {{radius, color, fillColor:color, fillOpacity:fillOp, weight:1.2}});
      m.bindPopup(popupHtml(s, term), {{maxWidth:480, className:"vp"}});
      m.bindTooltip(`<b>${{esc(s.school)}}</b> · ${{esc(s.secao_id)}} · ${{fmt(s.total_votes)}} votos`);
      m.addTo(markersLayer);
    }});
  }}

  function onChange() {{
    const selected = resolveC(document.getElementById("cfi").value);
    const name = selected ? selected.name : null;
    updateKpis(name);
    updateStats(name);
    renderMarkers(selected);
    document.querySelectorAll(".ci-row").forEach((el,i) => {{
      el.classList.toggle("active", selected && candidates[i] && candidates[i].name === selected.name);
    }});
  }}

  function init() {{
    const m = window["{map_var}"];
    if (!m) {{ setTimeout(init, 50); return; }}
    map = m;

    // Markers layer — always created first so UI works even if heatmap CDN fails
    markersLayer = L.layerGroup().addTo(map);

    // Heatmap — optional; degrades gracefully if leaflet-heat not loaded
    try {{
      if (typeof L.heatLayer === "function") {{
        heatLayer = L.heatLayer(heatPayload.data, {{
          radius: 25, blur: 15, minOpacity: 0.35,
          gradient: {{"0.2":"#0033ff","0.45":"#39ff14","0.7":"#ffb300","1.0":"#ff3366"}}
        }}).addTo(map);
      }} else {{
        console.warn("Vesper: leaflet-heat not loaded — heatmap disabled.");
        document.getElementById("tog-heat").parentElement.style.opacity = "0.4";
        document.getElementById("tog-heat").disabled = true;
      }}
    }} catch(err) {{
      console.warn("Vesper: heatmap init failed:", err);
    }}

    populateLegend();
    populateCandList();

    // Pre-select primary candidate
    const init_name = heatPayload.candidate;
    if (init_name) {{
      document.getElementById("cfi").value = init_name;
      const initC = resolveC(init_name);
      updateKpis(init_name);
      updateStats(init_name);
      renderMarkers(initC);
      document.querySelectorAll(".ci-row").forEach((el,i) => {{
        el.classList.toggle("active", candidates[i] && candidates[i].name === init_name);
      }});
    }}

    document.getElementById("tog-heat").addEventListener("change", e => {{
      if (!heatLayer) return;
      if (e.target.checked) heatLayer.addTo(map); else heatLayer.remove();
    }});
    document.getElementById("tog-mrk").addEventListener("change", e => {{
      if (e.target.checked) markersLayer.addTo(map); else markersLayer.remove();
    }});
    document.getElementById("cfi").addEventListener("input",  onChange);
    document.getElementById("cfi").addEventListener("change", onChange);
    document.getElementById("intel-clear").addEventListener("click", () => {{
      document.getElementById("cfi").value = "";
      onChange();
    }});
  }}

  init();
}})();
</script>
"""
    fmap.get_root().html.add_child(folium.Element(js_code))

    out_path = output_path or (OUTPUTS_DIR / f"intel_report_marica_{ano}_T{turno}.html")
    fmap.save(str(out_path))
    logger.success(f"Intel Report saved → {out_path}")
    return out_path


# --- Guard utilities ---

def _resolve_candidate_name(df: pd.DataFrame, candidate_name: str, ano: int, turno: int) -> str:
    """Resolve user input (name/number/partial) into a unique candidate name for a cycle."""
    subset = df[(df["ano"] == ano) & (df["turno"] == turno)].copy()
    if subset.empty:
        raise ValueError(f"No records found for ano={ano}, turno={turno}.")

    candidate_text = str(candidate_name).strip()
    name_match = subset["nome_candidato"].astype(str).str.contains(candidate_text, case=False, na=False)
    if "numero_candidato" in subset.columns:
        number_match = subset["numero_candidato"].astype(str).str.contains(candidate_text, case=False, na=False)
    else:
        number_match = False

    resolved = subset[name_match | number_match]["nome_candidato"].dropna().astype(str).unique().tolist()
    if not resolved:
        raise ValueError(f"Candidate '{candidate_name}' was not found for ano={ano}, turno={turno}.")
    return sorted(resolved, key=len)[0]


def _performance_color(is_green: bool, intensity: float) -> str:
    """Build a green/red HSL color with progressive intensity."""
    t = max(0.0, min(float(intensity), 1.0))
    hue = 120 if is_green else 0
    saturation = 72 if is_green else 80
    lightness = 86 - int(42 * t)
    return f"hsl({hue} {saturation}% {lightness}%)"

def _require_geo_columns(df: pd.DataFrame) -> None:
    """Assert latitude/longitude columns exist."""
    missing = [c for c in ("latitude", "longitude") if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing geospatial columns: {missing}. "
            "Run geocoder.geocode_dataframe() before visualization."
        )


def _require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """Assert a list of required columns exist in the DataFrame."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"DataFrame has: {df.columns.tolist()}"
        )
