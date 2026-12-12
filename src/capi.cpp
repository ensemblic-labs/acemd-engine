// C API of the engine (capi.h): the Python layer's entry point. Exceptions (fail(), CUDA errors) are caught here and
// returned as an error status with the message in acemd5_last_error().
#include "capi.h"

#include <cuda_runtime.h>

#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "engine_input.hpp"
#include "log.hpp"
#include "simulation.hpp"

struct acemd5_engine {
  int device = -1;
  acemd::ArrayMap arrays;
  std::vector<acemd::BiasHook> biasHooks;
  std::unique_ptr<acemd::Simulation> sim;
};

namespace {
thread_local std::string gError;

template <typename F>
int guarded(acemd5_engine* h, F&& f) {
  try {
    if (!h) acemd::fail("null engine handle");
    if (h->device >= 0 && cudaSetDevice(h->device) != cudaSuccess) acemd::fail("cannot select device %d", h->device);
    f();
    acemd::log_flush();
    return 0;
  } catch (const std::exception& e) {
    acemd::log_flush();
    gError = e.what();
  } catch (...) {
    acemd::log_flush();
    gError = "unknown error";
  }
  return -1;
}
}  // namespace

extern "C" {

int acemd5_api_version(void) { return 1; }

int acemd5_bias_api_version(void) { return 2; }

const char* acemd5_last_error(void) { return gError.c_str(); }

void acemd5_set_log_callback(acemd5_log_callback cb) { acemd::set_log_callback(cb); }

acemd5_engine* acemd5_create(int device) {
  auto h = std::make_unique<acemd5_engine>();
  h->device = device;
  if (guarded(h.get(), [&] {
        cudaDeviceProp prop;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
          acemd::fail("no CUDA device available");
        acemd::log_printf("# ACEMD 5 engine on device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);
      }))
    return nullptr;
  return h.release();
}

int acemd5_set_array(acemd5_engine* h, const char* name, char type, int rank, const uint64_t* shape, const void* data) {
  return guarded(h, [&] {
    if (!name || rank < 0 || rank > 8 || (rank && !shape)) acemd::fail("set_array: bad arguments");
    acemd::ArrayRecord r;
    r.type = type;
    r.shape.assign(shape, shape + rank);
    const size_t n = r.size();
    if (n && !data) acemd::fail("set_array '%s': no data", name);
    if (type == 'f') r.f.assign(static_cast<const double*>(data), static_cast<const double*>(data) + n);
    else if (type == 'l') r.l.assign(static_cast<const int64_t*>(data), static_cast<const int64_t*>(data) + n);
    else acemd::fail("set_array '%s': type must be 'f' or 'l'", name);
    h->arrays[name] = std::move(r);
  });
}

int acemd5_set_string(acemd5_engine* h, const char* name, const char* value) {
  return guarded(h, [&] {
    if (!name || !value) acemd::fail("set_string: bad arguments");
    acemd::ArrayRecord r;
    r.type = 's';
    r.s = value;
    r.shape = {r.s.size()};
    h->arrays[name] = std::move(r);
  });
}

int acemd5_add_bias_hook(acemd5_engine* h, const char* name, acemd5_bias_compute_fn compute_fn,
                         acemd5_bias_step_fn step_fn, int64_t step_period, void* user_data) {
  return acemd5_add_bias_hook_ex(h, name, compute_fn, step_fn, step_period, 0u, user_data);
}

int acemd5_add_bias_hook_ex(acemd5_engine* h, const char* name, acemd5_bias_compute_fn compute_fn,
                            acemd5_bias_step_fn step_fn, int64_t step_period, unsigned int flags, void* user_data) {
  return guarded(h, [&] {
    if (!compute_fn && !step_fn) acemd::fail("add_bias_hook: compute_fn and step_fn cannot both be null");
    if (step_period < 0) acemd::fail("add_bias_hook: step_period must be >= 0");
    acemd::BiasHook hook;
    hook.name = (name && *name) ? name : ("Bias " + std::to_string(h->biasHooks.size()));
    hook.compute = compute_fn;
    hook.onStep = step_fn;
    hook.stepPeriod = step_period;
    hook.flags = flags;
    hook.userData = user_data;
    h->biasHooks.push_back(std::move(hook));
  });
}

int acemd5_clear_bias_hooks(acemd5_engine* h) {
  return guarded(h, [&] { h->biasHooks.clear(); });
}

int acemd5_initialize(acemd5_engine* h) {
  return guarded(h, [&] {
    h->sim.reset();
    const acemd::EngineInput in = acemd::build_engine_input(h->arrays);
    h->arrays.clear();
    h->sim = std::make_unique<acemd::Simulation>(in, h->biasHooks);
  });
}

int acemd5_run(acemd5_engine* h) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("run: not initialized");
    h->sim->run();
  });
}

int acemd5_step(acemd5_engine* h, int64_t steps) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("step: not initialized");
    if (steps < 0) acemd::fail("step: steps must be >= 0");
    h->sim->step((long)steps);
  });
}

int acemd5_set_state(acemd5_engine* h, const double* positions, const double* velocities,
                     const double* box, const double* tilt) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("set_state: not initialized");
    h->sim->set_state(positions, velocities, box, tilt);
  });
}

int acemd5_potential_energy(acemd5_engine* h, double* energy_kcal) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("potential_energy: not initialized");
    if (!energy_kcal) acemd::fail("potential_energy: null output pointer");
    *energy_kcal = h->sim->potential_energy();
  });
}

int acemd5_recompute_forces(acemd5_engine* h, int drop_graphs) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("recompute_forces: not initialized");
    h->sim->recompute_forces(drop_graphs != 0);
  });
}

int acemd5_natoms(acemd5_engine* h) {
  int n = -1;
  if (guarded(h, [&] {
        if (!h->sim) acemd::fail("natoms: not initialized");
        n = h->sim->natoms();
      }))
    return -1;
  return n;
}

int acemd5_get_state(acemd5_engine* h, double* positions, double* velocities, double* box, double* tilt, int64_t* step) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("get_state: not initialized");
    const size_t n = (size_t)h->sim->natoms();
    if (positions) { const auto p = h->sim->positions(); std::memcpy(positions, p.data(), sizeof(double) * 3 * n); }
    if (velocities) { const auto v = h->sim->velocities(); std::memcpy(velocities, v.data(), sizeof(double) * 3 * n); }
    if (box) { const auto b = h->sim->box(); std::memcpy(box, b.data(), sizeof(double) * 3); }
    if (tilt) { const auto t = h->sim->box_tilt(); std::memcpy(tilt, t.data(), sizeof(double) * 3); }
    if (step) *step = h->sim->step();
  });
}

int acemd5_get_forces(acemd5_engine* h, double* forces) {
  return guarded(h, [&] {
    if (!h->sim) acemd::fail("get_forces: not initialized");
    if (!forces) acemd::fail("get_forces: null buffer");
    const size_t n = (size_t)h->sim->natoms();
    const auto f = h->sim->forces();
    std::memcpy(forces, f.data(), sizeof(double) * 3 * n);
  });
}

void acemd5_destroy(acemd5_engine* h) {
  if (!h) return;
  guarded(h, [&] { h->sim.reset(); });  // frees the device memory on the engine's device
  delete h;
}

}  // extern "C"
