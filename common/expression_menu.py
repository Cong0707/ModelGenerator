"""按静息神态排列表情。显示名、姿态键和运动通道分离，关键帧序号依赖插入顺序。"""


def rest_curve(u, form, skew=0.):
    """Local lip centre in mm; the physical seam and surrounding sheen share this arc."""
    span, rise = form["span"], form["rise"]
    edge = form.get("quartic", .21 * rise)
    z = form["centre"] + (rise - edge)*u*u + edge*u**4 + form.get("tilt", 0.)*u
    if ripple := form.get("ripple", 0.):
        from numpy import cos, pi
        z = z + ripple*(1. - u*u)*cos(2.*pi*u)
    return span*u + .9*skew, z + .35*abs(skew) + .17*skew*span*u


def menu(options):
    """Select an ordered repertoire by its resting expression, never by mesh type."""
    rest = options.get("rest", "自然微笑")
    if rest not in ("自然微笑", "平静"):
        raise ValueError("首项必须是自然微笑或平静")
    smile_first = rest == "自然微笑"
    sheet = {}

    def pose(name, label, **state):
        sheet[name] = (name + " " + label, state)

    def smiles():
        pose("浅笑", "Faint smile", mouth="faint", blush=.55)
        pose("微笑", "Smile", mouth="smile", blush=.6, squint=.25, brow_raise=.15)
        pose("开心", "Happy", mouth={"smile": .45, "ah": .55}, blush=.7, squint=.35, brow_raise=.35)
        pose("闭眼笑", "Smiling, eyes closed", blink=1., mouth="smile", blush=.7, brow_raise=.3)

    if smile_first:
        resting = dict(mouth="smile", blush=.60)
        natural = dict(mouth=(11.1, 1.87, -.50, 0., .62, 1.), mouth_skew=.08, blush=.66,
                       brow_angle=.08, brow_raise=.08, highlight_size=1.33)
        natural.update(options.get("smile", {}))
        pose("自然微笑", "Natural smile", **natural)
        pose("平静", "Calm", mouth=(6.9, -.25, 0., 0., .55, .9), blush=.39)
        pose("惊讶", "Surprised", mouth="gasp", wide=.82, brow_raise=.54, blush=.42, pupil=.85,
             highlight_size=1.4)
        pose("害羞", "Shy", mouth=(7.2, -.3, -.2, 0., .58, 1.), mouth_skew=.24, blush=1.,
             gaze_x=-.36, gaze_y=-.38, squint=.26, brow_angle=.66, brow_raise_r=.13)
        pose("鼓腮", "Puffed cheeks", mouth="pout", puff=1., mouth_skew=.32, brow_angle=-.43,
             blink=.08, blush=.74)
        pose("闭眼轻笑", "Closed-eye smile", blink=1., mouth=(11.6, 2.22, -.54, 0., .62, 1.),
             mouth_skew=.19, blush=.68, brow_raise=.12)
        pose("认真", "Focused", mouth="neutral", brow_angle=-.94, blink=.18, blush=.29)
        pose("委屈", "Hurt", mouth="sad", brow_angle=.98, brow_raise=-.24, gaze_y=-.22, blink=.06,
             tear=.45, blush=.62, pupil=1.12, highlight_size=1.48)
        pose("俏皮微笑", "Playful smile", mouth="smile", blush=.78, wide=.62, brow_raise=.48,
             brow_angle=.25, gaze_x=.05, mouth_skew=.12, highlight_size=1.45)
        smiles()
    else:
        resting = dict(mouth="smile", blush=.60, brow_raise=.15)
        pose("平静", "Calm")
        smiles()
        pose("害羞", "Shy", mouth="faint", blush=1., gaze_x=-.55, gaze_y=-.45, brow_raise=.15, brow_angle=.45)
        pose("惊讶", "Surprised", wide=.9, brow_raise=.7, mouth="open", open=.35)

    pose("说话", "Speaking", mouth="ah")
    pose("难过", "Sad", mouth="sad", brow_angle=.9, gaze_y=-.35, blink=.12)
    pose("含泪", "In tears", mouth="sad", brow_angle=1., tear=1., blink=.08)
    pose("严厉", "Stern", brow_angle=-1., blink=.2)
    pose("冷淡", "Cold", blink=.32, gaze_x=.2)
    pose("闭眼", "Eyes closed", blink=1.)
    pose("单眼眨", "Wink", blink_l=1., mouth="smile", blush=.6, brow_raise_r=.3)
    pose("看向她的左边", "Looking to her left", gaze_x=.9)
    pose("看向她的右边", "Looking to her right", gaze_x=-.9)
    if not smile_first:
        pose("自信", "Confident", mouth="cocky", brow_raise_l=.62, squint=.27)
        pose("露齿", "Grin", mouth="grin", squint=.55, blush=.5)
        pose("大笑", "Laugh", mouth="laugh", blink=1., brow_raise=.46)
        pose("吹气", "Blow", mouth="blow", gaze_y=-.31, brow_angle=.25)
        pose("呼喊", "Shout", mouth="shout", wide=.59, brow_angle=-.68)
        pose("右眼眨", "Right wink", blink_r=1., mouth="faint", brow_raise_l=.25)
    pose("眼中有光", "Light in her eyes", eye_glow=.4, iris_reflection={}, reflection=.35)

    resting.update(options.get("smile_rest", {}))
    for name, change in options.get("sheet", {}).items():
        label, state = sheet[name]
        sheet[name] = (label, {**state, **change})
    return dict(rest=rest, default_smile=options.get("default_smile", smile_first),
                smile_rest=resting, calm_rest=options.get("calm_rest", {}), sheet=sheet,
                neutral_seam_mm=options.get("neutral_seam_mm", {}))


def bind_poses(layers):
    """Resolve semantic IDs *after* merging the template, without modifying shared dictionaries."""
    expressions = layers["expressions"]
    rest, sheet = expressions["rest"], expressions["sheet"]
    if next(iter(sheet), None) != rest:
        raise ValueError("菜单首项与静息表情不一致")
    motion = dict(layers["oralmotion_v8"])
    library = motion["poses"]
    # A label can change without changing the pose ID. Only collect IDs on this sheet.
    missing = sheet.keys() - library.keys()
    if missing:
        raise ValueError(f"缺少口型通道：{sorted(missing)}")
    motion["rest"] = rest
    motion["poses"] = {key: (dict(library[key][0]), library[key][1]) for key in sheet}
    motion["poses"][rest] = ({}, 0.)
    # Additional articulations enter as complete poses; the mandatory opening library
    # is never filtered. check_sheet still verifies a full weight for *every* opening.
    openings = dict(motion["openings"])
    for pose, (name, profile) in motion.pop("articulations").items():
        if pose in sheet:
            openings[name] = profile
    motion["openings"] = openings
    shape = dict(motion.pop("rest_shapes")[rest])
    shape.update(expressions["neutral_seam_mm"])
    motion["rest_seam"] = shape
    layers["oralmotion_v8"] = motion
