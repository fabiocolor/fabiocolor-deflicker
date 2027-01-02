# Controls

Fabiocolor Deflicker looks at each frame together with up to five frames on
either side, inside the same shot. The neighbours are lined up with optical
flow, then blended where they agree with the frame, which evens out brightness
and colour. The blend also softens grain, so grain and fine detail from the
original frame are put back at the end.

The command-line option for each control is in brackets.
`fabiocolor-deflicker guide` says which control answers which fault of a
result.

## Flicker

**Movement** (`--movement slow|moderate|fast`, default Slow). How far the
picture can move between frames. Slow suits locked-off and slow shots and
renders fastest. Use Moderate or Fast for pans, handheld camera and action,
where Slow can miss the motion.

**Brightness Tolerance** (`--brightness-tolerance`, 0 to 100, default 100).
How different a neighbouring frame's brightness can be and still be used. A
neighbour's weight falls off as its difference grows, and this sets how
quickly. Lower it if moving highlights or flashes smear into the next frames.
At 100 the correction is strongest.

**Colour Tolerance** (`--colour-tolerance`, 0 to 100, default 100). The same
for colour. Lower it if colours bleed between frames, for example a red object
passing a grey wall.

**Motion Tolerance** (`--motion-tolerance`, 0 to 100, default 100). How much
the optical flow is trusted where it is uncertain. Lower it if fast movement
leaves ghosts or double edges.

## Texture

**Texture Recovery** (`--texture-recovery`, 0 to 100%, default 100). How much
grain and fine detail from the original frame is put back after the flicker is
evened out. 0 keeps only the flicker correction and gives the smoothest
result.

**Texture Scale** (`--texture-scale resolution|height`, default By resolution).
The size of the grain that is put back. By resolution follows the image
resolution. By height follows the picture height, as earlier versions did. Use
it to match renders made with them.

## Other

**Source Frame Rate** (`--source-frame-rate`, 0 to 240, default 0). The real
frame rate, for hosts that report it wrongly. 0 uses the host's rate. It is
only recorded with the render. Frames are never retimed, and the result does
not change.

## Picture area

The effect works on the picture it is given. To keep it away from part of the
frame, such as the optical sound track or the frame edges, give it only the
part to work on. It then measures and corrects that part as a picture of its
own, and nothing outside it is read or changed.

In a host this is the host's own tool, and the plugin has no control for it. A
region of interest drawn in DustBuster+ gives the plugin only that region. A
window in Resolve, a shape in Phoenix or a mask in Nuke keeps the result
inside it. On the command line it is `--region X,Y,WIDTH,HEIGHT`, in pixels
from the top left corner of the picture.

## Shot boundaries

In a host, temporal context stops at the edit points the host reports, so the
effect can sit on a whole timeline and every shot is handled on its own. Shots
shorter than eleven frames use the frames they have. On the command line the
shot is the whole sequence on disk, unless `--shot-range` or `--cut` say
otherwise.
