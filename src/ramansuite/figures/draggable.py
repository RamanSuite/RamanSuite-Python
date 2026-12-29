"""Every label and legend in a figure can be dragged with the mouse (draggable.m).

Press on a text placed in a plot (not an axis label or title) or on a legend,
drag, release. Double-click puts it back where it was drawn. Text and
legends with a gid starting "rs:" report the move to fig.rs_on_label_moved
(tag, pos), [x, y] in data units for a text, the legend's [x, y, w, h] in
axes fractions, or (tag, None) after a double-click, so a figure redrawn
from a description (the Figures stage) keeps the move.
"""

from __future__ import annotations


def draggable(fig) -> None:
    if fig is None or getattr(fig, "_rs_draggable", None) is not None:
        return
    state = {"obj": None}
    cids = [fig.canvas.mpl_connect("button_press_event", lambda e: _press(fig, e, state)),
            fig.canvas.mpl_connect("motion_notify_event", lambda e: _move(fig, e, state)),
            fig.canvas.mpl_connect("button_release_event", lambda e: _release(fig, e, state))]
    fig._rs_draggable = cids


def _hit(fig, event):
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None and lg.get_visible() and lg.contains(event)[0]:
            return lg, ax
        skip = {id(ax.title), id(ax.xaxis.label), id(ax.yaxis.label),
                id(getattr(ax, "_left_title", None)), id(getattr(ax, "_right_title", None))}
        for t in reversed(ax.texts):
            if id(t) in skip or not t.get_visible():
                continue
            if t.contains(event)[0]:
                return t, ax
    return None, None


def _press(fig, event, state):
    if event.button != 1:
        return
    obj, ax = _hit(fig, event)
    if obj is None:
        return
    from matplotlib.legend import Legend
    if event.dblclick:
        _put_back(fig, obj)
        return
    if isinstance(obj, Legend):
        if not hasattr(obj, "_rs_home"):
            obj._rs_home = (obj._loc, obj.get_bbox_to_anchor())
        bb = obj.get_window_extent()
        state.update(obj=obj, ax=ax, start=(bb.x0, bb.y0), cp=(event.x, event.y), legend=True)
    else:
        if not hasattr(obj, "_rs_home"):
            obj._rs_home = obj.get_position()
        state.update(obj=obj, ax=ax, start=ax.transData.transform(obj.get_position()),
                     cp=(event.x, event.y), legend=False)


def _move(fig, event, state):
    obj = state.get("obj")
    if obj is None or event.x is None:
        return
    ax = state["ax"]
    dx, dy = event.x - state["cp"][0], event.y - state["cp"][1]
    x0, y0 = state["start"]
    if state["legend"]:
        p = ax.transAxes.inverted().transform((x0 + dx, y0 + dy))
        obj.set_loc((float(p[0]), float(p[1])))
    else:
        p = ax.transData.inverted().transform((x0 + dx, y0 + dy))
        obj.set_position((float(p[0]), float(p[1])))
    fig.canvas.draw_idle()


def _release(fig, event, state):
    obj = state.get("obj")
    if obj is None:
        return
    state["obj"] = None
    if state["legend"]:
        bb = obj.get_window_extent().transformed(state["ax"].transAxes.inverted())
        pos = [float(bb.x0), float(bb.y0), float(bb.width), float(bb.height)]
    else:
        pos = [float(v) for v in obj.get_position()]
    _tell_owner(fig, obj, pos)


def _put_back(fig, obj):
    from matplotlib.legend import Legend
    if hasattr(obj, "_rs_home"):
        if isinstance(obj, Legend):
            obj.set_loc(obj._rs_home[0])
        else:
            obj.set_position(obj._rs_home)
        del obj._rs_home
        fig.canvas.draw_idle()
    _tell_owner(fig, obj, None)


def _tell_owner(fig, obj, pos):
    tag = str(obj.get_gid() or "")
    if not tag.startswith("rs:"):
        return
    f = getattr(fig, "rs_on_label_moved", None)
    if callable(f):
        f(tag, pos)
