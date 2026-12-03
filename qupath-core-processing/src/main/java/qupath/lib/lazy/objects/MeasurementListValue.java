/*
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
 */
package qupath.lib.lazy.objects;

import qupath.lib.lazy.interfaces.LazyNumericValue;
import qupath.lib.objects.PathObject;

/**
 * Value extracted from an object's measurement list.
 */
public class MeasurementListValue implements LazyNumericValue<PathObject> {

    private record SchemaIdx(qupath.lib.rust.RustMeasurementList.Schema schema, int idx) {}

    private final String name;
    private volatile SchemaIdx cachedSchemaIdx;

    MeasurementListValue(final String name) {
        this.name = name;
    }

    @Override
    public String getName() {
        return name;
    }

    @Override
    public String getHelpText() {
        return "'" + name + "' value from the object's measurement list";
    }

    @Override
    public Number getValue(PathObject pathObject) {
        if (pathObject != null) {
            var ml = pathObject.getMeasurementList();
            if (ml instanceof qupath.lib.rust.RustMeasurementList rml) {
                var sc = rml.getSharedSchemaIfUnmodified();
                if (sc != null) {
                    var c = cachedSchemaIdx;
                    int idx;
                    if (c != null && c.schema() == sc) {
                        idx = c.idx();
                    } else {
                        idx = sc.indexOf(name);
                        cachedSchemaIdx = new SchemaIdx(sc, idx);
                    }
                    if (idx < 0)
                        return null;
                    return rml.getDirectByIndex(idx);
                }
            }
            var val = ml.get(name);
            if (Double.isNaN(val) && !ml.containsKey(name))
                return null;
            return val;
        } else {
            return null;
        }
    }
}
