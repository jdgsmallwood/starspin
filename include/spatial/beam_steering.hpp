#pragma once

#include "spatial/common.hpp"

enum class SteeringGainFormat { CoarseOrFine, FineProcessing };

// Pulsar folding requires the fine-processing schema even with one fine bin.
// Other observing apps retain their legacy coarse calibration in that case.
template <typename T>
BeamSteering<T> make_beam_steering(
    CommonArgs &args, int num_buffers,
    const std::unordered_map<int, int> &beam_mapping,
    SteeringGainFormat gain_format = SteeringGainFormat::CoarseOrFine) {
  typename T::FineAntennaGains gains{};
  const bool calibrate = !args.beam_targets.empty() && args.apply_gains;
  if (calibrate) {
    if (T::NR_FINE_CHANNELS > 1 ||
        gain_format == SteeringGainFormat::FineProcessing) {
      gains = get_fine_beam_gains_structure<T>(args, beam_mapping);
    } else {
      const auto coarse =
          !args.canonical_recv_perm.empty()
              ? get_gains_structure_canonical<T>(args, beam_mapping)
              : get_gains_structure<T>(args);
      for (size_t channel = 0; channel < T::NR_CHANNELS; ++channel)
        gains[channel] = coarse[channel];
    }
  }
  return BeamSteering<T>(args.beam_targets, args.antenna_positions,
                         beam_mapping, args.frequency_plan,
                         args.min_freq_channel, args.array_location,
                         args.steering_update_interval_seconds, num_buffers,
                         calibrate ? &gains : nullptr, args.steering_utc);
}
