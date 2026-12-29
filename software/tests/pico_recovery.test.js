const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

test('Pico session resumes after hidden, frame freeze, hand loss and socket failure', () => {
  let component, now = 100, valid = true;
  const sockets = [];
  class Socket {
    static OPEN = 1;
    constructor() { sockets.push(this); this.sent = []; }
    open() { this.readyState = 1; this.onopen(); }
    close() { this.readyState = 3; }
    send(value) { this.sent.push(JSON.parse(value)); }
  }
  const entity = () => Object.assign(new EventTarget(), {
    object3D: { position: {x: 0, y: 0, z: 0}, rotation: {}, quaternion: {} },
    setAttribute() {},
  });
  const session = Object.assign(new EventTarget(), {
    visibilityState: 'visible',
    inputSources: ['left', 'right'].map(handedness => ({
      handedness, gripSpace: {}, gamepad: { axes: [], buttons: [] },
    })),
  });
  const xr = {
    getSession: () => session, getReferenceSpace: () => ({}),
    getFrame: () => ({getViewerPose: () => ({}), getPose: () => valid}),
  };
  vm.runInNewContext(fs.readFileSync(__dirname + '/../../XLeVR/web-ui/vr_app.js', 'utf8'), {
    AFRAME: {registerComponent: (_, c) => { component = c; }},
    THREE: {MathUtils: {radToDeg: () => 0}}, WebSocket: Socket,
    document: Object.assign(new EventTarget(), {querySelector: entity}),
    window: Object.assign(new EventTarget(), {location: {hostname: 'test'}}),
    performance: {now: () => now},
  });
  component.el = Object.assign(entity(), {renderer: {xr}});
  component.createAxisIndicators = () => {};
  component.init();
  component.tick();
  sockets[0].open();
  component.tick();
  assert.equal(sockets[0].sent.length, 1);
  session.visibilityState = 'hidden';
  session.dispatchEvent(new Event('visibilitychange'));
  component.tick();
  assert.equal(sockets[0].readyState, 3);
  session.visibilityState = 'visible';
  component.tick();
  sockets[1].open();
  sockets[0].onclose();
  component.tick();
  assert.equal(sockets[1].sent.length, 1);
  now += 1000;
  component.tick();
  assert.equal(sockets[1].readyState, 3);
  sockets[2].onclose();
  component.tick();
  assert.equal(sockets.length, 3);
  now += 500;
  component.tick();
  sockets[3].open();
  valid = false;
  component.tick();
  assert.equal(sockets[3].readyState, 3);
  valid = true;
  component.tick();
  sockets[4].open();
  component.tick();
  assert.equal(sockets[4].sent.length, 1);
  component.remove();
});
