package qupath.lib.gui.scripting;

import java.util.HashMap;
import java.util.Map;
import java.util.prefs.AbstractPreferences;
import java.util.prefs.Preferences;
import java.util.prefs.PreferencesFactory;

/** Isolate both roots, including macOS preferences that ignore user.home. */
public final class TestPreferences implements PreferencesFactory {
    private final Preferences user = new Node(null, "");
    private final Preferences system = new Node(null, "");
    public Preferences userRoot() { return user; }
    public Preferences systemRoot() { return system; }

    private static final class Node extends AbstractPreferences {
        private final Map<String, String> values = new HashMap<>();
        private final Map<String, Node> children = new HashMap<>();
        Node(Node parent, String name) { super(parent, name); }
        protected String getSpi(String key) { return values.get(key); }
        protected void putSpi(String key, String value) { values.put(key, value); }
        protected void removeSpi(String key) { values.remove(key); }
        protected void removeNodeSpi() { ((Node)parent()).children.remove(name()); }
        protected String[] keysSpi() { return values.keySet().toArray(String[]::new); }
        protected String[] childrenNamesSpi() { return children.keySet().toArray(String[]::new); }
        protected AbstractPreferences childSpi(String name) {
            return children.computeIfAbsent(name, n -> new Node(this, n));
        }
        protected void syncSpi() {}
        protected void flushSpi() {}
    }
}
