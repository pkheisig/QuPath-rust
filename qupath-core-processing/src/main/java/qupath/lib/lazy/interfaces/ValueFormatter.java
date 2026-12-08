/*
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
 */
package qupath.lib.lazy.interfaces;

import qupath.lib.common.GeneralTools;

import java.math.BigInteger;
import java.math.RoundingMode;
import java.text.DecimalFormat;
import java.text.DecimalFormatSymbols;
import java.text.NumberFormat;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Helper class for formatting numbers to have specified decimal places.
 */
class ValueFormatter {

    // Thread-local cache avoids global synchronized(format) contention during parallel table/TSV export!
    private static final ThreadLocal<Map<Locale, Map<Integer, NumberFormat>>> formatters =
            ThreadLocal.withInitial(java.util.HashMap::new);

    private static final char UNSUPPORTED_LOCALE = '\0';
    private static final ConcurrentHashMap<Locale, Character> FAST_LOCALE_SEP = new ConcurrentHashMap<>();

    private static final long[] POW10_LONG = {
            1L, 10L, 100L, 1_000L, 10_000L, 100_000L, 1_000_000L
    };
    private static final double[] POW10_DOUBLE = {
            1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0, 1_000_000.0
    };
    private static final double MAX_FAST_SCALED = 1e12;

    private static final ThreadLocal<FastBuf> FAST_BUF = ThreadLocal.withInitial(FastBuf::new);

    private static final class FastBuf {
        final StringBuilder sb = new StringBuilder(32);
        final char[] fracChars = new char[8];
        Locale lastLocale;
        char lastSep = UNSUPPORTED_LOCALE;

        char getFastSeparator(Locale locale) {
            if (locale == lastLocale)
                return lastSep;
            char sep = fastDecimalSeparator(locale);
            lastLocale = locale;
            lastSep = sep;
            return sep;
        }
    }

    /**
     * Get a string representation of an object for display in a table, or empty string if the object is null.
     * See {@link #formatNumber(double, int)} for more detail of how {@code decimalPlaces} is deciphered.
     */
    static String getStringValue(final Object val, final int decimalPlaces) {
        if (val == null)
            return "";
        if (val instanceof Number num) {
            if (isFloat(num))
                return formatNumber(num.doubleValue(), decimalPlaces);
        }
        return Objects.toString(val);
    }

    private static boolean isFloat(final Number val) {
        // Probably double or possibly float, so check those first - then easier to exclude known integers
        return (val instanceof Double || val instanceof Float || !isInteger(val));
    }

    private static boolean isInteger(final Number val) {
        return val instanceof Integer ||
                val instanceof Long ||
                val instanceof BigInteger ||
                val instanceof Byte ||
                val instanceof Short ||
                val instanceof AtomicInteger ||
                val instanceof AtomicLong;
    }

    private static String formatNumber(double val, int decimalPlaces) {
        if (Double.isNaN(val))
            return "NaN";
        if (decimalPlaces == 0)
            // If no decimal places, just round
            return Long.toString(Math.round(val));
        if (decimalPlaces == LazyValue.DEFAULT_DECIMAL_PLACES) {
            // Use default (adaptive) number of decimal places
            return applyDefaultFormatting(val);
        } else if (decimalPlaces == Integer.MAX_VALUE) {
            // For max value, use the default string representation
            return Double.toString(val);
        } else {
            var locale = Locale.getDefault(Locale.Category.FORMAT);
            boolean stripTrailing = decimalPlaces < 0;
            int dp = stripTrailing ? -decimalPlaces : decimalPlaces;
            String fast = tryFastFormat(val, dp, stripTrailing, locale);
            if (fast != null)
                return fast;
            // Get a thread-local formatter with a fixed number of decimal places (lock-free!)
            var cache = formatters.get().computeIfAbsent(locale, k -> new java.util.HashMap<>());
            var format = cache.computeIfAbsent(decimalPlaces, n -> createFormat(locale, decimalPlaces));
            return format.format(val);
        }
    }

    private static String applyDefaultFormatting(double val) {
        int dp;
        var absVal = Math.abs(val);
        if (absVal > 1000)
            dp = 1;
        else if (absVal > 10)
            dp = 2;
        else if (absVal > 1)
            dp = 3;
        else
            dp = 4;
        String fast = tryFastFormat(val, dp, true, Locale.getDefault(Locale.Category.FORMAT));
        if (fast != null)
            return fast;
        return GeneralTools.formatNumber(val, dp);
    }

    /**
     * Zero-allocation ThreadLocal StringBuilder integer-scaled decimal formatter matching
     * {@link DecimalFormat} ({@link RoundingMode#HALF_EVEN}) bit-for-bit.
     * Falls back to {@code null} (handled by {@link DecimalFormat}) for non-finite values,
     * very large magnitudes, non-standard locales, negative-zero rounding, or near-.5 ties.
     */
    private static String tryFastFormat(double val, int dp, boolean stripTrailing, Locale locale) {
        if (!Double.isFinite(val) || dp < 1 || dp > 6)
            return null;
        FastBuf buf = FAST_BUF.get();
        char sep = buf.getFastSeparator(locale);
        if (sep == UNSUPPORTED_LOCALE)
            return null;

        boolean negative = Double.doubleToRawLongBits(val) < 0L;
        double absVal = Math.abs(val);
        double scaled = absVal * POW10_DOUBLE[dp];
        if (scaled > MAX_FAST_SCALED)
            return null;

        // Guard exact/near halfway (.5) ties so binary-vs-decimal rounding matches DecimalFormat 100%
        double frac = scaled - Math.floor(scaled);
        double eps = Math.max(1e-12, Math.ulp(scaled) * 8.0);
        if (Math.abs(frac - 0.5) <= eps)
            return null;

        long rounded = (long) Math.rint(scaled);
        if (negative && rounded == 0L)
            return null;

        long scale = POW10_LONG[dp];
        long intPart = rounded / scale;
        long fracPart = rounded % scale;

        StringBuilder sb = buf.sb;
        sb.setLength(0);
        if (negative)
            sb.append('-');
        sb.append(intPart);
        if (!stripTrailing) {
            sb.append(sep);
            char[] fc = buf.fracChars;
            long rem = fracPart;
            for (int i = dp - 1; i >= 0; i--) {
                fc[i] = (char) ('0' + (rem % 10L));
                rem /= 10L;
            }
            sb.append(fc, 0, dp);
        } else if (fracPart != 0L) {
            sb.append(sep);
            char[] fc = buf.fracChars;
            long rem = fracPart;
            for (int i = dp - 1; i >= 0; i--) {
                fc[i] = (char) ('0' + (rem % 10L));
                rem /= 10L;
            }
            int end = dp;
            while (end > 0 && fc[end - 1] == '0')
                end--;
            sb.append(fc, 0, end);
        }
        return sb.toString();
    }

    private static char fastDecimalSeparator(Locale locale) {
        Character cached = FAST_LOCALE_SEP.get(locale);
        if (cached != null)
            return cached;
        char sep = computeFastDecimalSeparator(locale);
        FAST_LOCALE_SEP.put(locale, sep);
        return sep;
    }

    private static char computeFastDecimalSeparator(Locale locale) {
        NumberFormat nf = NumberFormat.getInstance(locale);
        if (!(nf instanceof DecimalFormat df))
            return UNSUPPORTED_LOCALE;
        DecimalFormatSymbols sym = df.getDecimalFormatSymbols();
        if (sym.getZeroDigit() != '0' || sym.getMinusSign() != '-')
            return UNSUPPORTED_LOCALE;
        if (!df.getPositivePrefix().isEmpty() || !df.getPositiveSuffix().isEmpty())
            return UNSUPPORTED_LOCALE;
        if (!"-".equals(df.getNegativePrefix()) || !df.getNegativeSuffix().isEmpty())
            return UNSUPPORTED_LOCALE;
        if (df.getMultiplier() != 1 || df.getRoundingMode() != RoundingMode.HALF_EVEN)
            return UNSUPPORTED_LOCALE;
        char decSep = sym.getDecimalSeparator();
        return (decSep == '.' || decSep == ',') ? decSep : UNSUPPORTED_LOCALE;
    }

    private static NumberFormat createFormat(Locale locale, int nDecimalPlaces) {
        var format = NumberFormat.getInstance(locale);
        format.setGroupingUsed(false); // Avoid adding extra commas or points!
        if (nDecimalPlaces < 0) {
            format.setMaximumFractionDigits(-nDecimalPlaces);
        } else {
            format.setMinimumFractionDigits(nDecimalPlaces);
            format.setMaximumFractionDigits(nDecimalPlaces);
        }
        return format;
    }

}
